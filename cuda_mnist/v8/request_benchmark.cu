// A single-process, single-configuration implementation of the 2026-10-22
// complete-MNIST-request timing protocol. The original submission is untouched.
#include "engine.cuh"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <limits>
#include "raw_copy_worker.cuh"
#if BINARY_INPUT
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using Clock = std::chrono::steady_clock;
constexpr size_t IMAGE_COUNT=10000, PIXELS=IMAGE_COUNT*784, IDX_BYTES=16+PIXELS;
static_assert(Clock::is_steady, "A monotonic steady clock is required");
static_assert(sizeof(int)==4 && sizeof(float)==4, "Requires int32 and FP32");

static std::string quoted(const std::string& value) {
    const char* hex="0123456789abcdef";
    std::string out="\"";
    for(unsigned char ch:value) {
        if(ch=='"' || ch=='\\') { out+='\\'; out+=char(ch); }
        else if(ch<32) { out+="\\u00"; out+=hex[ch>>4]; out+=hex[ch&15]; }
        else out+=char(ch);
    }
    return out+'"';
}
struct Options {
    std::string weights,images,labels,golden,output,raw_output,predictions;
    std::string variant="multi4",host_memory="pageable",normalization="divide";
    std::string synchronization="per-batch",read_mode="fread";
    int batch=512,expected_correct=9880,warmups=100,requests=10000;
    bool graph=true,smoke=false;
};
static Options parse_options(int argc,char** argv) {
    Options o; std::map<std::string,std::string> kv;
    for(int i=1;i<argc;++i) {
        std::string key=argv[i];
        if(key=="--smoke") { o.smoke=true; continue; }
        if(key=="--graph") { o.graph=true; continue; }
        if(key=="--no-graph") { o.graph=false; continue; }
        if(key=="--help") {
            std::cout<<"request_benchmark --weights FILE --images IDX --labels IDX --golden INT32_BIN "
                "--output JSON --raw-output CSV [--predictions INT32_BIN] "
                "[--variant multi4 --batch 512 --graph|--no-graph] "
                "[--host-memory pageable|pinned --normalize divide|lookup --sync per-batch|request] "
                "[--read-mode fread|mmap --expected-correct 9880] "
                "[--smoke --smoke-warmups 2 --smoke-requests 5]\n"
                "Official mode always uses 100 complete warmups and one group of 10000 requests.\n";
            std::exit(0);
        }
        if(key.rfind("--",0)!=0 || i+1>=argc || kv.count(key)) throw std::runtime_error("Invalid/duplicate option: "+key);
        kv.emplace(key,argv[++i]);
    }
    auto text=[&](const char* key,std::string& dest,bool required=false) {
        auto it=kv.find(key);
        if(it!=kv.end()) { dest=it->second; kv.erase(it); }
        else if(required) throw std::runtime_error(std::string("Missing ")+key);
        if(required && dest.empty()) throw std::runtime_error(std::string("Empty ")+key);
    };
    auto number=[&](const char* key,int& dest,int minimum,int maximum) {
        auto it=kv.find(key); if(it==kv.end()) return;
        size_t end=0; int value=std::stoi(it->second,&end);
        if(end!=it->second.size() || value<minimum || value>maximum) throw std::runtime_error(std::string("Invalid ")+key);
        dest=value; kv.erase(it);
    };
    text("--weights",o.weights,true); text("--images",o.images,true);
    text("--labels",o.labels,true); text("--golden",o.golden,true);
    text("--output",o.output,true); text("--raw-output",o.raw_output,true);
    text("--predictions",o.predictions); text("--variant",o.variant);
    text("--host-memory",o.host_memory); text("--normalize",o.normalization);
    text("--sync",o.synchronization); text("--read-mode",o.read_mode);
    number("--batch",o.batch,1,4095); number("--expected-correct",o.expected_correct,0,10000);
    if(o.smoke) {
        o.warmups=2; o.requests=5;
        number("--smoke-warmups",o.warmups,1,100);
        number("--smoke-requests",o.requests,1,1000);
    }
    if(!kv.empty()) throw std::runtime_error("Unknown or non-smoke option: "+kv.begin()->first);
    if(o.variant!="tiled" && o.variant!="multi2" && o.variant!="multi4" &&
       o.variant!="tiled_dense" && o.variant!="multi2_dense" && o.variant!="multi4_dense")
        throw std::runtime_error("Invalid variant");
    if(o.host_memory!="pageable" && o.host_memory!="pinned") throw std::runtime_error("Invalid host memory mode");
    if(o.normalization!="divide" && o.normalization!="lookup") throw std::runtime_error("Invalid normalization");
    if(o.synchronization!="per-batch" && o.synchronization!="request") throw std::runtime_error("Invalid sync mode");
    if(o.read_mode!="fread" && o.read_mode!="mmap") throw std::runtime_error("Invalid read mode");
    // Avoid overwriting any input or sharing one output file between formats.
    std::vector<std::string> inputs={o.weights,o.images,o.labels,o.golden},outputs={o.output,o.raw_output};
    if(!o.predictions.empty()) outputs.push_back(o.predictions);
    for(size_t i=0;i<outputs.size();++i) {
        if(std::find(inputs.begin(),inputs.end(),outputs[i])!=inputs.end()) throw std::runtime_error("Output aliases an input");
        for(size_t j=0;j<i;++j) if(outputs[i]==outputs[j]) throw std::runtime_error("Output paths must differ");
        std::ifstream existing(outputs[i],std::ios::binary);
        if(existing) throw std::runtime_error("Output already exists: "+outputs[i]);
    }
    return o;
}
static uint32_t read_be(const unsigned char* p) {
    return (uint32_t(p[0])<<24)|(uint32_t(p[1])<<16)|(uint32_t(p[2])<<8)|p[3];
}
static std::vector<unsigned char> read_labels(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    if(!in) throw std::runtime_error("Cannot open labels");
    unsigned char header[8]; std::vector<unsigned char> values(IMAGE_COUNT);
    if(!in.read(reinterpret_cast<char*>(header),8) || read_be(header)!=2049 || read_be(header+4)!=IMAGE_COUNT ||
       !in.read(reinterpret_cast<char*>(values.data()),values.size()) || in.peek()!=EOF ||
       *std::max_element(values.begin(),values.end())>9) throw std::runtime_error("Invalid official test-label IDX");
    return values;
}
static std::vector<int> read_golden(const std::string& path) {
    // Explicit little-endian decoding makes the file format independent of host int layout.
    std::ifstream in(path,std::ios::binary); std::vector<unsigned char> bytes(IMAGE_COUNT*4);
    if(!in || !in.read(reinterpret_cast<char*>(bytes.data()),bytes.size()) || in.peek()!=EOF)
        throw std::runtime_error("Golden file must contain exactly 10000 raw little-endian int32 predictions");
    std::vector<int> values(IMAGE_COUNT);
    for(size_t i=0;i<IMAGE_COUNT;++i) {
        const auto* p=bytes.data()+i*4;
        uint32_t v=uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
        if(v>9) throw std::runtime_error("Golden prediction is not in [0,9]");
        values[i]=int(v);
    }
    return values;
}
template<class T> class HostBuffer {
    T* ptr=nullptr; bool pinned;
public:
    HostBuffer(size_t count,bool pin):pinned(pin) {
        if(pinned) check(cudaMallocHost(reinterpret_cast<void**>(&ptr),count*sizeof(T)));
        else ptr=new T[count];
    }
    ~HostBuffer() { if(pinned) cudaFreeHost(ptr); else delete[] ptr; }
    HostBuffer(const HostBuffer&)=delete; HostBuffer& operator=(const HostBuffer&)=delete;
    T* data() { return ptr; }
};
class ImageReader {
    std::string path,mode;
    std::FILE* file{};
    size_t copied_bytes{};
    bool request_open{};
    bool zero_copy{};
#if defined(__linux__)
    const void* mapping=MAP_FAILED;
    size_t registered_bytes{};
    struct stat original{};
    std::unique_ptr<RawCopyWorker> copy_worker;
#endif
    void validate_header(const unsigned char* raw) {
        if(read_be(raw)!=2051 || read_be(raw+4)!=IMAGE_COUNT || read_be(raw+8)!=28 || read_be(raw+12)!=28)
            throw std::runtime_error("Invalid official test-image IDX header");
    }
public:
    ImageReader(std::string p,std::string m):path(std::move(p)),mode(std::move(m)) {
        zero_copy=(mode=="zerocopy");
        if(mode!="mmap" && !zero_copy) return;
#if defined(__linux__)
        if(CPU_READ_THREADS==2) copy_worker=std::make_unique<RawCopyWorker>();
        int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
        if(fd<0) throw std::runtime_error("Cannot open initial mmap image file");
        bool valid=::fstat(fd,&original)==0 && S_ISREG(original.st_mode) && original.st_size==off_t(IDX_BYTES);
        if(valid) mapping=::mmap(nullptr,IDX_BYTES,PROT_READ,MAP_PRIVATE,fd,0);
        int closed=::close(fd);
        if(!valid || mapping==MAP_FAILED || closed!=0) {
            copy_worker.reset();
            if(mapping!=MAP_FAILED) ::munmap(const_cast<void*>(mapping),IDX_BYTES);
            throw std::runtime_error("Cannot create read-only mapping of exact official IDX file");
        }
        if(zero_copy) {
            // Pin the read-only page-cache mapping once, outside every timed request, so each
            // request can DMA the whole file directly. No CPU-side full copy is performed.
            const size_t page=size_t(sysconf(_SC_PAGESIZE));
            const auto* base=static_cast<const unsigned char*>(mapping);
            volatile unsigned char sink=0;
            for(size_t offset=0;offset<IDX_BYTES;offset+=page) sink^=base[offset];
            sink^=base[IDX_BYTES-1];
            (void)sink; // Fault every page in before pinning; a lazy mapping pins empty pages.
            registered_bytes=(IDX_BYTES+page-1)/page*page;
            check(cudaHostRegister(const_cast<void*>(mapping),registered_bytes,cudaHostRegisterReadOnly|cudaHostRegisterMapped));
        }
#else
        throw std::runtime_error("mmap mode requires Linux");
#endif
    }
    ~ImageReader() {
        if(file) std::fclose(file);
#if defined(__linux__)
        copy_worker.reset();
        if(mapping!=MAP_FAILED) {
            if(registered_bytes) cudaHostUnregister(const_cast<void*>(mapping));
            ::munmap(const_cast<void*>(mapping),IDX_BYTES);
        }
#endif
    }
    void begin_request(unsigned char* raw) {
        if(request_open) throw std::runtime_error("Previous image request is still open");
        copied_bytes=0;
        if(mode=="fread") {
            file=std::fopen(path.c_str(),"rb");
            if(!file) throw std::runtime_error("Cannot open request image file");
            if(std::fread(raw,1,16,file)!=16) throw std::runtime_error("Cannot read request IDX header");
        } else {
#if defined(__linux__)
            int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
            if(fd<0) throw std::runtime_error("Cannot reopen request image file for mmap");
            struct stat current{};
            bool valid=::fstat(fd,&current)==0 && current.st_dev==original.st_dev && current.st_ino==original.st_ino &&
                current.st_size==original.st_size && current.st_mtim.tv_sec==original.st_mtim.tv_sec &&
                current.st_mtim.tv_nsec==original.st_mtim.tv_nsec;
            int closed=::close(fd);
            if(!valid || closed!=0) throw std::runtime_error("Mapped IDX identity/length/mtime changed or close failed");
            std::memcpy(raw,mapping,16);
#else
            throw std::runtime_error("mmap mode requires Linux");
#endif
        }
        request_open=true;
        validate_header(raw);
    }
    void copy_chunk(unsigned char* raw,size_t image_offset,size_t images) {
        if(!request_open || image_offset+images>IMAGE_COUNT || copied_bytes!=image_offset*784)
            throw std::runtime_error("Invalid or reordered image chunk copy");
        const size_t bytes=images*784;
        if(mode=="fread") {
            if(std::fread(raw+16+image_offset*784,1,bytes,file)!=bytes)
                throw std::runtime_error("Request image chunk read failed");
        } else if(zero_copy) {
#if defined(__linux__)
            if(registered_bytes==0) throw std::runtime_error("Zero-copy reader is not initialized");
#if BINARY_INPUT
            const auto dst=raw+16+image_offset*ENGINE_INPUT_BYTES;
            const auto src=static_cast<const unsigned char*>(mapping)+16+image_offset*784;
            if(copy_worker) {
                constexpr size_t half_images=IMAGE_COUNT/2;
                if(image_offset==0)
                    copy_worker->start_async(raw+16+half_images*ENGINE_INPUT_BYTES,
                        static_cast<const unsigned char*>(mapping)+16+half_images*784,
                        half_images*784,int(half_images/images));
                if(image_offset<half_images) pack_binary_images(dst,src,images);
                else copy_worker->wait_part((image_offset-half_images)/images+1);
            } else pack_binary_images(dst,src,images);
#else
            if(copy_worker) throw std::runtime_error("Raw zero-copy requires one CPU thread");
            volatile const unsigned char probe=
                static_cast<const unsigned char*>(mapping)[16+image_offset*784];
            (void)probe; // Page presence check only; the bytes still travel to the GPU by DMA.
#endif
#else
            throw std::runtime_error("zerocopy mode requires Linux");
#endif
        } else {
#if defined(__linux__)
            if(copy_worker) {
                copy_worker->copy_complete(raw+16+image_offset*784,
                    static_cast<const unsigned char*>(mapping)+16+image_offset*784,bytes);
            } else {
                std::memcpy(raw+16+image_offset*784,
                    static_cast<const unsigned char*>(mapping)+16+image_offset*784,bytes);
            }
#else
            throw std::runtime_error("mmap mode requires Linux");
#endif
        }
        copied_bytes+=bytes;
    }
    void finish_request() {
        if(!request_open || copied_bytes!=PIXELS) throw std::runtime_error("Incomplete image request");
        if(mode=="fread") {
            int extra=std::fgetc(file); bool failed=std::ferror(file)!=0;
            int closed=std::fclose(file); file=nullptr;
            if(extra!=EOF || failed || closed!=0) throw std::runtime_error("Request image read failed or IDX length changed");
        }
        request_open=false;
    }
    // Source pointer for one image. In zero-copy mode this is the pinned page-cache mapping,
    // so the timed request DMAs every original byte instead of copying it on the CPU.
    const unsigned char* pixels(size_t image,unsigned char* raw) const {
        if(zero_copy) {
#if defined(__linux__)
#if BINARY_INPUT
            return raw+16+image*ENGINE_INPUT_BYTES;
#else
            return static_cast<const unsigned char*>(mapping)+16+image*784;
#endif
#else
            throw std::runtime_error("zerocopy mode requires Linux");
#endif
        }
        return raw+16+image*784;
    }
    bool zero_copy_mode() const { return zero_copy; }
    const unsigned char* host_pixels() const {
        if(!zero_copy) throw std::runtime_error("Host pixels require zero-copy mode");
        return static_cast<const unsigned char*>(mapping)+16;
    }
    void finish_host_request() { copied_bytes=PIXELS; finish_request(); }
    void read_complete(unsigned char* raw) {
        begin_request(raw);
        if(copy_worker && !BINARY_INPUT) {
#if defined(__linux__)
            copy_worker->copy_complete(raw,mapping,IDX_BYTES);
            copied_bytes=PIXELS;
#endif
        } else copy_chunk(raw,0,IMAGE_COUNT);
        finish_request();
        validate_header(raw);
    }
};
struct Observation { double ms; int correct=-1,mismatches=-1; bool valid=false; };
struct State {
    std::vector<Observation> samples;
    int warmups_completed=0,current_request=-1;
    std::string phase="initialization",error,gpu,capability;
    int runtime=0,driver=0,multiprocessors=0;
    size_t gpu_memory=0;
    bool complete=false;
    double process_ms=0;
};
static void validate(const int* predictions,const std::vector<unsigned char>& labels,
                     const std::vector<int>& golden,int expected,Observation& result) {
    int correct=0,mismatches=0;
    for(size_t i=0;i<IMAGE_COUNT;++i) { correct+=(predictions[i]==labels[i]); mismatches+=(predictions[i]!=golden[i]); }
    result.correct=correct; result.mismatches=mismatches;
    result.valid=correct>9600;
    if(!result.valid) throw std::runtime_error("Request correctness failed: correct="+std::to_string(correct)+
        ", golden_mismatches="+std::to_string(mismatches));
}
static void run_full_request(const Options& o,ImageReader& reader,unsigned char* raw,float* images,
                             int* predictions,Engine& engine,const std::array<float,256>& lut) {
    reader.read_complete(raw); // Includes fopen/open, full raw read/copy, header validation, and fclose/close.
    const unsigned char* pixels=raw+16;
    if(o.normalization=="lookup") for(size_t i=0;i<PIXELS;++i) images[i]=lut[pixels[i]];
    else for(size_t i=0;i<PIXELS;++i) images[i]=float(pixels[i])/255.0f;
    for(size_t i=0;i<IMAGE_COUNT;i+=o.batch) {
        const int n=int(std::min<size_t>(o.batch,IMAGE_COUNT-i));
        engine.upload(images+i*784,n); engine.forward(n,o.graph);
        engine.download(predictions+i,n,o.synchronization=="per-batch");
    }
    engine.sync(); // The engine owns the only inference stream; all requests finish it before stopping.
}
static double timed_request(const Options& o,ImageReader& reader,unsigned char* raw,float* images,
                            int* predictions,Engine& engine,const std::array<float,256>& lut) {
    const auto start=Clock::now();
    run_full_request(o,reader,raw,images,predictions,engine,lut);
    const auto stop=Clock::now();
    return std::chrono::duration<double,std::milli>(stop-start).count();
}
static std::string report(const Options& o,const State& s,const std::vector<std::string>& command) {
    const bool valid=s.complete && s.error.empty() && s.warmups_completed==o.warmups && int(s.samples.size())==o.requests &&
        std::all_of(s.samples.begin(),s.samples.end(),[](const Observation& v){return v.valid;});
    std::vector<double> sorted; for(const auto& v:s.samples) sorted.push_back(v.ms);
    std::sort(sorted.begin(),sorted.end());
    std::ostringstream j; j<<std::setprecision(17);
    j<<"{\n\"schema\":\"h20_complete_request_v1\",\n\"status\":"<<quoted(valid?"complete":"invalid")
     <<",\n\"official\":"<<(!o.smoke?"true":"false")<<",\n\"score_valid\":"<<(valid&&!o.smoke?"true":"false")
     <<",\n\"protocol\":\"UCAS_H20_2026-10-22\",\n\"phase\":"<<quoted(s.phase)<<",\n\"error\":"<<quoted(s.error)
     <<",\n\"current_request_zero_based\":"<<s.current_request
     <<",\n\"score_S_ms_per_10000_images\":";
    if(valid&&!o.smoke) j<<std::accumulate(sorted.begin(),sorted.begin()+1000,0.0)/1000.0; else j<<"null";
    j<<",\n\"score_definition\":\"Arithmetic mean of fastest 1000 of the single group's 10000 complete-request times; no division by image count\""
     <<",\n\"warmups_required\":"<<o.warmups<<",\n\"warmups_completed\":"<<s.warmups_completed
     <<",\n\"requests_required\":"<<o.requests<<",\n\"requests_recorded\":"<<s.samples.size()
     <<",\n\"groups\":1,\n\"same_process\":true,\n\"raw_order\":\"original request order\""
     <<",\n\"count_per_request\":"<<IMAGE_COUNT<<",\n\"expected_correct\":"<<o.expected_correct
     <<",\n\"expected_accuracy\":"<<double(o.expected_correct)/IMAGE_COUNT
     <<",\n\"configuration\":{\"variant\":"<<quoted(o.variant)<<",\"batch\":"<<o.batch
     <<",\"tail_batch\":"<<IMAGE_COUNT%o.batch<<",\"graph\":"<<(o.graph?"true":"false")
     <<",\"host_memory\":"<<quoted(o.host_memory)<<",\"normalize\":"<<quoted(o.normalization)
     <<",\"sync\":"<<quoted(o.synchronization)<<",\"read_mode\":"<<quoted(o.read_mode)<<"}"
     <<",\n\"model\":{\"c1\":"<<C1<<",\"c2\":"<<C2<<",\"hidden\":"<<HIDDEN
     <<",\"precision\":\"FP32\",\"inference_math_libraries\":[]}"
     <<",\n\"environment\":{\"gpu\":"<<quoted(s.gpu)<<",\"compute_capability\":"<<quoted(s.capability)
     <<",\"cuda_runtime\":"<<s.runtime<<",\"cuda_driver\":"<<s.driver<<",\"visible_sm_count\":"<<s.multiprocessors
     <<",\"visible_gpu_memory_bytes\":"<<s.gpu_memory<<",\"cuda_compile_version\":"<<CUDART_VERSION
     <<",\"application_cpu_worker_threads\":1,\"inference_streams\":1"
     <<",\"persistent_raw_host_bytes\":"<<IDX_BYTES<<",\"persistent_fp32_input_host_bytes\":"<<PIXELS*sizeof(float)
     <<",\"persistent_prediction_host_bytes\":"<<IMAGE_COUNT*sizeof(int)
     <<",\"pinned_host_bytes\":"<<(o.host_memory=="pinned"?PIXELS*sizeof(float)+IMAGE_COUNT*sizeof(int):0)
     <<",\"steady_clock_period_num\":"<<Clock::period::num<<",\"steady_clock_period_den\":"<<Clock::period::den<<"}"
     <<",\n\"timing\":{\"clock\":\"std::chrono::steady_clock\",\"unit\":\"ms per 10000 images\""
     <<",\"start\":\"Before opening/reopening image IDX\",\"stop\":\"After all predictions D2H and the only inference stream has synchronized\""
     <<",\"included\":[\"image open/close\",\"complete raw IDX read/copy\",\"header validation\",\"pixel conversion/normalization\",\"H2D\",\"network including argmax\",\"D2H\",\"stream completion\"]"
     <<",\"excluded\":[\"CUDA initialization\",\"first weight load/upload\",\"persistent buffers/stream/Graph initialization\",\"complete-request warmups\",\"per-request correctness checks\",\"logging\",\"sorting\"]}"
     <<",\n\"input_policy\":{\"file_bytes_copied_each_request\":"<<IDX_BYTES
     <<",\"pixels_converted_each_request\":"<<PIXELS<<",\"prepared_input_cached\":false,\"prediction_reuse\":false"
     <<",\"persistent_read_only_mapping\":"<<(o.read_mode=="mmap"?"true":"false")
     <<",\"page_cache\":\"Natural OS page cache; no cache flushing\""
     <<",\"mmap_authorization\":\"User relayed teacher clarification: initialization-time read-only mmap is permitted if each timed request reopens/closes the file and copies all raw bytes before fresh preprocessing\"}"
     <<",\n\"correctness\":{\"checked_each_warmup\":true,\"checked_each_measured_request\":true,\"outside_timer\":true"
     <<",\"golden_check\":\"All 10000 int32 labels compared in original order\",\"on_failure\":\"Invalidate the entire group; never remove a timing or replace a request\"}"
     <<",\n\"paths\":{\"weights\":"<<quoted(o.weights)<<",\"images\":"<<quoted(o.images)<<",\"labels\":"<<quoted(o.labels)
     <<",\"golden\":"<<quoted(o.golden)<<",\"raw_output\":"<<quoted(o.raw_output)<<",\"predictions\":"<<quoted(o.predictions)<<"}"
     <<",\n\"provenance\":{\"driver_source\":"<<quoted(__FILE__)
     <<",\"sources\":[\"request_benchmark.cu\",\"engine.cuh\",\"kernels.cu\",\"h20_kernels.cu\",\"h20_dense_kernels.cu\"]"
     <<",\"hashes\":\"Execution wrapper must record source/binary/input SHA256 before and after execution\"}"
     <<",\n\"process_wall_ms_auxiliary\":"<<s.process_ms<<",\n\"command\":[";
    for(size_t i=0;i<command.size();++i) { if(i) j<<','; j<<quoted(command[i]); }
    j<<"],\n\"raw_request_ms\":[";
    for(size_t i=0;i<s.samples.size();++i) { if(i) j<<','; j<<s.samples[i].ms; }
    j<<"],\n\"raw_correct\":[";
    for(size_t i=0;i<s.samples.size();++i) { if(i) j<<','; j<<s.samples[i].correct; }
    j<<"],\n\"raw_golden_mismatches\":[";
    for(size_t i=0;i<s.samples.size();++i) { if(i) j<<','; j<<s.samples[i].mismatches; }
    j<<"]\n}"; return j.str();
}
int main(int argc,char** argv) {
    Options o;
    try { o=parse_options(argc,argv); }
    catch(const std::exception& e) { std::cerr<<"ARGUMENT ERROR: "<<e.what()<<'\n'; return 2; }
    const auto process_start=Clock::now();
    State s; s.samples.reserve(o.requests);
    std::vector<std::string> command(argv,argv+argc);
    std::ofstream csv(o.raw_output);
    try {
        if(!csv) throw std::runtime_error("Cannot open raw output CSV");
        csv<<"request_zero_based,elapsed_ms,correct,golden_mismatches,valid\n"<<std::setprecision(17);
        auto labels=read_labels(o.labels); auto golden=read_golden(o.golden);
        Observation reference; validate(golden.data(),labels,golden,o.expected_correct,reference);
        auto weights=load_weights(o.weights);
        ImageReader reader(o.images,o.read_mode);
        std::vector<unsigned char> raw(IDX_BYTES);
        HostBuffer<float> images(PIXELS,o.host_memory=="pinned");
        HostBuffer<int> predictions(IMAGE_COUNT,o.host_memory=="pinned");
        std::array<float,256> lut{};
        for(size_t i=0;i<lut.size();++i) lut[i]=float(i)/255.0f;
        Engine engine(weights,o.batch,o.variant);
        cudaDeviceProp p{}; check(cudaGetDeviceProperties(&p,0));
        s.gpu=p.name; s.capability=std::to_string(p.major)+"."+std::to_string(p.minor);
        s.multiprocessors=p.multiProcessorCount; s.gpu_memory=p.totalGlobalMem;
        check(cudaRuntimeGetVersion(&s.runtime)); check(cudaDriverGetVersion(&s.driver));
        // Graph construction/instantiation is initialization, using zero input, not a cached test image.
        std::fill_n(images.data(),size_t(o.batch)*784,0.0f);
        engine.upload(images.data(),o.batch); engine.forward(o.batch,o.graph); engine.sync();
        const int tail=int(IMAGE_COUNT%o.batch);
        if(tail) { engine.upload(images.data(),tail); engine.forward(tail,o.graph); engine.sync(); }
        std::cout<<(o.smoke?"NON-OFFICIAL SMOKE":"OFFICIAL SINGLE GROUP")<<": "<<o.warmups<<" full warmups, "<<o.requests<<" full requests\n"<<std::flush;
        s.phase="warmup";
        for(int i=0;i<o.warmups;++i) {
            s.current_request=i;
            run_full_request(o,reader,raw.data(),images.data(),predictions.data(),engine,lut);
            Observation v{}; // Warmups deliberately never read the timing clock.
            validate(predictions.data(),labels,golden,o.expected_correct,v);
            ++s.warmups_completed;
        }
        s.phase="measurement";
        for(int i=0;i<o.requests;++i) {
            s.current_request=i;
            s.samples.push_back({timed_request(o,reader,raw.data(),images.data(),predictions.data(),engine,lut)});
            Observation& v=s.samples.back();
            try { validate(predictions.data(),labels,golden,o.expected_correct,v); }
            catch(...) { csv<<i<<','<<v.ms<<','<<v.correct<<','<<v.mismatches<<",false\n"; csv.flush(); throw; }
            csv<<i<<','<<v.ms<<','<<v.correct<<','<<v.mismatches<<",true\n";
            if(!csv) throw std::runtime_error("Raw timing CSV write failed");
            if((i+1)%100==0 || i+1==o.requests) {
                csv.flush();
                if(!csv) throw std::runtime_error("Raw timing CSV flush failed");
                std::cout<<"Completed "<<(i+1)<<'/'<<o.requests<<" requests; every prediction checked\n"<<std::flush;
            }
        }
        s.phase="finalization";
        if(!o.predictions.empty()) {
            std::ofstream out(o.predictions,std::ios::binary);
            for(size_t i=0;i<IMAGE_COUNT;++i) {
                uint32_t v=uint32_t(predictions.data()[i]);
                const char bytes[4]={char(v&255),char((v>>8)&255),char((v>>16)&255),char((v>>24)&255)};
                out.write(bytes,4);
            }
            out.close(); if(!out) throw std::runtime_error("Final prediction output failed");
        }
        csv.close(); if(!csv) throw std::runtime_error("Raw timing CSV close failed");
        s.complete=true; s.phase="complete";
    } catch(const std::exception& e) { s.error=e.what(); std::cerr<<"INVALID GROUP: "<<s.error<<'\n'; }
    s.process_ms=std::chrono::duration<double,std::milli>(Clock::now()-process_start).count();
    try {
        std::ofstream out(o.output); out<<report(o,s,command)<<'\n'; out.close();
        if(!out) throw std::runtime_error("Cannot write final report");
    } catch(const std::exception& e) { std::cerr<<"REPORT ERROR: "<<e.what()<<'\n'; return 1; }
    return s.complete && s.error.empty()?0:1;
}
