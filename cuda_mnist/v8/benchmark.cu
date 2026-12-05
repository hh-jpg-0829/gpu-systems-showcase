// The public benchmark reuses the archived V8 graph and kernels.
// Its input reader and verification are separate from the historical H20 P0 runner.
#define main archived_request_benchmark_main
#include "request_benchmark.cu"
#undef main

#include <cerrno>
#include <filesystem>

namespace {

constexpr size_t chunk_count=4, stream_count=2;
constexpr size_t chunk_images=IMAGE_COUNT/chunk_count;
constexpr size_t read_images=64;

class ImageFd {
    int fd;
public:
    explicit ImageFd(const std::string& path):fd(::open(path.c_str(),O_RDONLY|O_CLOEXEC)) {
        if(fd<0) throw std::runtime_error("Cannot open IDX images: "+path);
    }
    ImageFd(const ImageFd&)=delete;
    ImageFd& operator=(const ImageFd&)=delete;
    ~ImageFd() { ::close(fd); }
    int get() const { return fd; }
    struct stat identity() const {
        struct stat info{};
        if(::fstat(fd,&info)!=0 || !S_ISREG(info.st_mode) || info.st_size!=off_t(IDX_BYTES))
            throw std::runtime_error("Expected an uncompressed 10,000-image MNIST IDX file");
        return info;
    }
};

void pread_exact(int fd,unsigned char* target,size_t bytes,off_t offset) {
    while(bytes) {
        const auto got=::pread(fd,target,bytes,offset);
        if(got<0 && errno==EINTR) continue;
        if(got<=0) throw std::runtime_error("Incomplete IDX read");
        target+=got;
        bytes-=size_t(got);
        offset+=got;
    }
}

class Inputs {
    const std::string path;
    const unsigned char* mapped=nullptr;
    struct stat initial{};
    std::array<unsigned char,read_images*784> scratch{};
public:
    Inputs(std::string p,bool use_mapping):path(std::move(p)) {
        if(use_mapping) {
            ImageFd file(path);
            initial=file.identity();
            void* data=::mmap(nullptr,IDX_BYTES,PROT_READ,MAP_PRIVATE,file.get(),0);
            if(data==MAP_FAILED) throw std::runtime_error("Cannot map IDX image file");
            mapped=static_cast<const unsigned char*>(data);
        }
    }
    Inputs(const Inputs&)=delete;
    Inputs& operator=(const Inputs&)=delete;
    ~Inputs() { if(mapped) ::munmap(const_cast<unsigned char*>(mapped),IDX_BYTES); }

    void request(HostBuffer<unsigned char>& packed,HostBuffer<int>& predictions,
                 std::array<Engine,stream_count>& engines) {
        ImageFd file(path);
        const auto info=file.identity();
        if(mapped && (info.st_dev!=initial.st_dev || info.st_ino!=initial.st_ino ||
                      info.st_mtim.tv_sec!=initial.st_mtim.tv_sec || info.st_mtim.tv_nsec!=initial.st_mtim.tv_nsec))
            throw std::runtime_error("Mapped IDX changed between requests");
        std::array<unsigned char,16> header{};
        if(mapped) std::memcpy(header.data(),mapped,header.size());
        else pread_exact(file.get(),header.data(),header.size(),0);
        if(read_be(header.data())!=2051 || read_be(header.data()+4)!=IMAGE_COUNT ||
           read_be(header.data()+8)!=28 || read_be(header.data()+12)!=28)
            throw std::runtime_error("Invalid MNIST image header");

        for(size_t chunk=0;chunk<chunk_count;++chunk) {
            const size_t first=chunk*chunk_images;
            auto* input=packed.data()+first*ENGINE_INPUT_BYTES;
            if(mapped) {
                pack_binary_images(input,mapped+16+first*784,chunk_images);
            } else {
                for(size_t i=0;i<chunk_images;i+=read_images) {
                    const size_t n=std::min(read_images,chunk_images-i);
                    pread_exact(file.get(),scratch.data(),n*784,off_t(16+(first+i)*784));
                    pack_binary_images(input+i*ENGINE_INPUT_BYTES,scratch.data(),n);
                }
            }
            engines[chunk%stream_count].enqueue_chunk(
                input,predictions.data()+first,int(chunk_images));
        }
        for(auto& engine:engines) engine.sync();
    }
};

void verify(const int* actual,const std::vector<int>& reference,
            const std::vector<unsigned char>& labels) {
    int correct=0, mismatches=0;
    for(size_t i=0;i<IMAGE_COUNT;++i) {
        correct+=actual[i]==labels[i];
        mismatches+=actual[i]!=reference[i];
    }
    if(correct!=9614 || mismatches)
        throw std::runtime_error("Expected 9614 correct and matching predictions; got "+
                                 std::to_string(correct)+" correct and "+
                                 std::to_string(mismatches)+" reference differences");
}
} // namespace

int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="--help") {
        std::cout<<"Usage: v8-bench mmap|pread smoke|benchmark IMAGES_IDX LABELS_IDX WEIGHTS REFERENCE\n";
        return 0;
    }
    try {
        if(argc!=7) throw std::runtime_error("Run with --help for the argument list");
        const std::string input=argv[1],mode=argv[2];
        if((input!="mmap" && input!="pread") || (mode!="smoke" && mode!="benchmark"))
            throw std::runtime_error("Expected mmap or pread, and smoke or benchmark");
        const bool smoke=mode=="smoke";
        static_assert(BINARY_INPUT && NETWORK_IMPL==7,"V8 requires packed input and DP4A");
        const auto labels=read_labels(argv[4]);
        const auto reference=read_golden(argv[6]);
        verify(reference.data(),reference,labels);
        const auto weights=load_weights(argv[5]);
        Inputs images(argv[3],input=="mmap");
        HostBuffer<unsigned char> packed(IMAGE_COUNT*ENGINE_INPUT_BYTES,true);
        HostBuffer<int> predictions(IMAGE_COUNT,true);
        std::array<Engine,stream_count> engines{
            Engine(weights,int(chunk_images),"multi2",true),
            Engine(weights,int(chunk_images),"multi2",true)
        };
        const auto request=[&] { images.request(packed,predictions,engines); };
        const auto check_result=[&] { verify(predictions.data(),reference,labels); };
        request();
        check_result();
        for(int i=0;i<(smoke?2:100);++i) { request(); check_result(); }

        std::vector<double> times(smoke?5:10000);
        for(auto& elapsed:times) {
            const auto start=Clock::now();
            request();
            const auto end=Clock::now();
            elapsed=std::chrono::duration<double,std::milli>(end-start).count();
            check_result();
        }
        std::sort(times.begin(),times.end());
        const auto count=std::max<size_t>(1,times.size()/10);
        const double latency=std::accumulate(times.begin(),times.begin()+count,0.0)/double(count);
        std::cout<<"V8 showcase ["<<mode<<", "<<input<<"] 9614/10000 correct; 0 reference differences; "
                 <<"fastest "<<count<<"/"<<times.size()<<" mean "<<std::fixed<<std::setprecision(6)
                 <<latency<<" ms/10k\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
