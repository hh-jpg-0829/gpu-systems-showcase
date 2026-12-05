// Independent V4 runner. Reuse the preserved IDX reader and exact validation.
#define main preserved_benchmark_main_not_invoked
#include "request_benchmark.cu"
#undef main
#include <filesystem>

static void verify_normalization() {
    std::array<unsigned char,256> raw{};
    std::array<float,256> expected{},actual{};
    for(int i=0;i<256;++i) { raw[i]=static_cast<unsigned char>(i); expected[i]=float(i)/255.0f; }
    Allocation bytes(256),values(256*sizeof(float));
    check(cudaMemcpy(bytes.ptr,raw.data(),256,cudaMemcpyHostToDevice));
    normalize_u8<<<1,256>>>(static_cast<unsigned char*>(bytes.ptr),static_cast<float*>(values.ptr),256);
    check(cudaGetLastError());
    check(cudaMemcpy(actual.data(),values.ptr,256*sizeof(float),cudaMemcpyDeviceToHost));
    if(std::memcmp(expected.data(),actual.data(),sizeof(expected))!=0)
        throw std::runtime_error("Normalization is not bit-identical for all 256 pixel values");
}

static void save_predictions(const std::filesystem::path& path,const int* p) {
    std::ofstream out(path,std::ios::binary);
    for(size_t i=0;i<IMAGE_COUNT;++i) {
        uint32_t v=static_cast<uint32_t>(p[i]);
        const char b[4]={char(v&255),char((v>>8)&255),char((v>>16)&255),char((v>>24)&255)};
        out.write(b,4);
    }
    out.close(); if(!out) throw std::runtime_error("Cannot save predictions");
}

int main(int argc,char** argv) {
    std::filesystem::path folder;
    bool output_allowed=false;
    try {
        std::map<std::string,std::string> args;
        for(int i=1;i<argc;++i) {
            std::string key=argv[i];
            if(key=="--help") {
                std::cout<<"--weights FILE --images IDX --labels IDX --golden BIN --expected-correct N "
                    "--output-dir NEW_DIR --mode smoke|dev|official [--input fp32|uint8] "
                    "[--batch 10000 --variant multi4|multi2 --dev-requests 500] "
                    "[--pipeline-chunks 1|2|4|8 --pipeline-streams 1|2]\n";
                return 0;
            }
            if(key.rfind("--",0)!=0 || i+1==argc || args.count(key)) throw std::runtime_error("Invalid/duplicate argument");
            args.emplace(key,argv[++i]);
        }
        auto take=[&](const char* key,std::string fallback="") {
            auto it=args.find(key); if(it==args.end()) return fallback;
            auto v=it->second; args.erase(it); return v;
        };
        auto required=[&](const char* key) { auto v=take(key); if(v.empty()) throw std::runtime_error(std::string("Missing ")+key); return v; };
        auto integer=[&](const char* key,int fallback,int low,int high) {
            auto v=take(key,std::to_string(fallback)); size_t used=0; int x=std::stoi(v,&used);
            if(used!=v.size() || x<low || x>high) throw std::runtime_error(std::string("Invalid ")+key);
            return x;
        };
        Options o;
        o.weights=required("--weights"); o.images=required("--images"); o.labels=required("--labels"); o.golden=required("--golden");
        const int expected=integer("--expected-correct",9880,9601,10000);
        folder=required("--output-dir"); const auto mode=take("--mode","smoke"),input=take("--input","uint8");
        const auto read_mode=take("--read-mode","fread");
        const int batch=integer("--batch",1024,1,10000),dev_requests=integer("--dev-requests",500,100,1000);
        const int pipeline_chunks=integer("--pipeline-chunks",1,1,8);
        const int pipeline_streams=integer("--pipeline-streams",1,1,2);
        const auto variant=take("--variant",C2<=8?"multi2":"multi4");
        if(!args.empty() || (mode!="smoke" && mode!="dev" && mode!="official") ||
           (input!="fp32" && input!="uint8") || (variant!="multi2" && variant!="multi4") ||
           (read_mode!="fread" && read_mode!="mmap" && read_mode!="zerocopy"))
            throw std::runtime_error("Unsupported configuration");
        const bool pipeline=pipeline_chunks>1;
        if(read_mode=="zerocopy" && !pipeline)
            throw std::runtime_error("Zero-copy reading requires the chunked pipeline");
        if(read_mode=="zerocopy" && mode=="dev")
            throw std::runtime_error("Zero-copy reading has no copied-input baseline block");
        if((pipeline_chunks!=1 && pipeline_chunks!=2 && pipeline_chunks!=4 && pipeline_chunks!=8) ||
           (!pipeline && pipeline_streams!=1) || (pipeline_streams==2 && pipeline_chunks<4) ||
           (pipeline && (input!="uint8" || batch!=10000 || !FULL_REQUEST_GRAPH ||
                        (CPU_READ_THREADS==2 && read_mode!="mmap") ||
                        (read_mode=="zerocopy" && CPU_READ_THREADS!=1))))
            throw std::runtime_error("Pipeline requires uint8, batch=10000, one CPU copy thread, whole-graph baseline, and chunks 2/4/8 with 1 or 2 streams");
        if(!std::filesystem::is_directory(folder)) throw std::runtime_error("Output directory must already exist");
        for(const char* name:{"raw_timings.csv","result.json","predictions_fp32.int32","predictions_uint8.int32"})
            if(std::filesystem::exists(folder/name)) throw std::runtime_error("Refusing to overwrite previous run");
        output_allowed=true;
        const bool official=mode=="official";
        const int warmups=mode=="smoke"?2:100,requests=official?10000:(mode=="dev"?dev_requests:5);
        const auto labels=read_labels(o.labels); const auto golden=read_golden(o.golden);
        Observation ref; validate(golden.data(),labels,golden,expected,ref);
        auto weights=load_weights(o.weights);
        cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop,0));
        if(mode!="smoke" && std::string(prop.name).find("H20")==std::string::npos)
            throw std::runtime_error("The historical timing protocol requires H20; use --mode smoke on another GPU");
        verify_normalization();
        ImageReader reader(o.images,read_mode);
        std::vector<unsigned char> raw_fp32(IDX_BYTES);
        HostBuffer<unsigned char> raw_u8(IDX_BYTES,true);
        HostBuffer<float> images(PIXELS,true);
        HostBuffer<int> predictions(IMAGE_COUNT,true);
        // All baseline and pipeline resources persist for the complete process.
        Engine engine_fp32(weights,batch,variant,false),engine_u8(weights,batch,variant,true);
        std::vector<std::unique_ptr<Engine>> pipeline_engines;
        if(pipeline) for(int i=0;i<pipeline_streams;++i)
            pipeline_engines.push_back(std::make_unique<Engine>(weights,int(IMAGE_COUNT)/pipeline_chunks,variant,true));
        o.batch=batch; o.variant=variant; o.graph=true; o.normalization="divide";
        o.host_memory="pinned"; o.synchronization="request"; o.read_mode=read_mode;
        std::array<float,256> unused_lut{};
        auto request=[&](bool u8,bool use_pipeline) {
            if(!u8) { run_full_request(o,reader,raw_fp32.data(),images.data(),predictions.data(),engine_fp32,unused_lut); return; }
            if(use_pipeline || reader.zero_copy_mode()) {
                reader.begin_request(raw_u8.data());
                const size_t chunk_images=IMAGE_COUNT/pipeline_chunks;
                for(int chunk=0;chunk<pipeline_chunks;++chunk) {
                    const size_t image=size_t(chunk)*chunk_images;
                    reader.copy_chunk(raw_u8.data(),image,chunk_images);
                    if(reader.zero_copy_mode())
                        pipeline_engines[chunk%pipeline_streams]->enqueue_chunk_direct(
                            reader.pixels(image,raw_u8.data()),predictions.data()+image,int(chunk_images));
                    else
                        pipeline_engines[chunk%pipeline_streams]->enqueue_chunk(
                            reader.pixels(image,raw_u8.data()),predictions.data()+image,int(chunk_images));
                }
                reader.finish_request();
                for(auto& engine:pipeline_engines) engine->sync();
                return;
            }
            reader.read_complete(raw_u8.data());
            if(FULL_REQUEST_GRAPH) { engine_u8.run_whole_request(raw_u8.data()+16,predictions.data(),10000); return; }
            for(size_t image=0;image<IMAGE_COUNT;image+=batch) {
                const int n=int(std::min<size_t>(batch,IMAGE_COUNT-image));
                engine_u8.upload_raw(raw_u8.data()+16+image*784,n);
                engine_u8.forward(n,true);
                engine_u8.download(predictions.data()+image,n,false);
            }
            engine_u8.sync();
        };
        // Instantiate every fixed-address Graph before any warmup or timing.
        if(!reader.zero_copy_mode()) {
            request(false,false); Observation init_a; validate(predictions.data(),labels,golden,expected,init_a);
            request(true,false); Observation init_b; validate(predictions.data(),labels,golden,expected,init_b);
        }
        if(pipeline) { request(true,true); Observation init_c; validate(predictions.data(),labels,golden,expected,init_c); }
        struct Block { std::string name,path; bool pipeline=false; int warmups_completed=0; std::vector<double> samples; };
        std::vector<Block> blocks;
        if(reader.zero_copy_mode() && mode!="official") blocks={{"ZC","uint8",true}};
        else if(mode=="dev" && pipeline) blocks={{"B1","uint8",false},{"C1","uint8",true},{"C2","uint8",true},{"B2","uint8",false}};
        else if(mode=="dev") blocks={{"A1","fp32"},{"B1","uint8"},{"B2","uint8"},{"A2","fp32"}};
        else if(mode=="smoke" && pipeline) blocks={{"B0_smoke","uint8",false},{"C_smoke","uint8",true}};
        else if(mode=="smoke") blocks={{"A_smoke","fp32"},{"B_smoke","uint8"}};
        else blocks={{"official",input,pipeline}};
        // Preallocate all timing storage; no per-request allocations within timer.
        for(auto& block:blocks) block.samples.resize(requests);
        std::ofstream csv(folder/"raw_timings.csv");
        if(!csv) throw std::runtime_error("Cannot open raw timing output");
        csv<<"block,input,pipeline,request_zero_based,global_zero_based,elapsed_ms,correct,golden_mismatches,valid\n"<<std::setprecision(17);
        int global=0;
        for(auto& block:blocks) {
            const bool u8=block.path=="uint8";
            std::cout<<"BEGIN "<<block.name<<" "<<block.path<<" pipeline="<<(block.pipeline?"true":"false")<<" warmups="<<warmups<<" requests="<<requests<<'\n'<<std::flush;
            for(int i=0;i<warmups;++i) { request(u8,block.pipeline); Observation v; validate(predictions.data(),labels,golden,expected,v); ++block.warmups_completed; }
            for(int i=0;i<requests;++i,++global) {
                const auto begin=Clock::now(); request(u8,block.pipeline); const auto end=Clock::now();
                const double ms=std::chrono::duration<double,std::milli>(end-begin).count();
                Observation v;
                try { validate(predictions.data(),labels,golden,expected,v); }
                catch(...) { csv<<block.name<<','<<block.path<<','<<(block.pipeline?"true":"false")<<','<<i<<','<<global<<','<<ms<<','<<v.correct<<','<<v.mismatches<<",false\n"; csv.flush(); throw; }
                block.samples[i]=ms;
                csv<<block.name<<','<<block.path<<','<<(block.pipeline?"true":"false")<<','<<i<<','<<global<<','<<ms<<','<<v.correct<<','<<v.mismatches<<",true\n";
                if(!csv) throw std::runtime_error("Raw CSV write failed");
                if((i+1)%100==0 || i+1==requests) { csv.flush(); std::cout<<block.name<<" checked "<<i+1<<'/'<<requests<<'\n'<<std::flush; }
            }
            save_predictions(folder/(u8?"predictions_uint8.int32":"predictions_fp32.int32"),predictions.data());
        }
        csv.close(); if(!csv) throw std::runtime_error("Raw CSV close failed");
        int runtime=0,driver=0; check(cudaRuntimeGetVersion(&runtime)); check(cudaDriverGetVersion(&driver));
        std::ofstream out(folder/"result.json");
        out<<std::setprecision(17)<<"{\"status\":\"complete\",\"mode\":"<<quoted(mode)
            <<",\"official\":"<<(official?"true":"false")<<",\"score_valid\":"<<(official?"true":"false")
            <<",\"images_per_request\":10000,\"expected_correct\":"<<expected<<",\"normalization_all_256_bit_exact\":true"
            <<",\"c1\":"<<C1<<",\"c2\":"<<C2<<",\"hidden\":"<<HIDDEN<<",\"batch\":"<<batch<<",\"variant\":"<<quoted(variant)
            <<",\"precision\":\"FP32\",\"gpu\":"<<quoted(prop.name)<<",\"cuda_runtime\":"<<runtime<<",\"cuda_driver\":"<<driver
            <<",\"async_engine_count\":"<<prop.asyncEngineCount
            <<",\"streams\":"<<(pipeline?pipeline_streams:1)<<",\"streams_allocated\":"<<(2+(pipeline?pipeline_streams:0))
            <<",\"cpu_worker_threads\":"<<CPU_READ_THREADS<<",\"input_bytes_per_request\":7840016"
            <<",\"pipeline_chunks\":"<<pipeline_chunks<<",\"pipeline_streams\":"<<pipeline_streams
            <<",\"pipeline_chunk_images\":"<<(pipeline?int(IMAGE_COUNT)/pipeline_chunks:0)
            <<",\"pipeline_host_buffer\":\"pinned\",\"pipeline_graphs_preinstantiated\":true"
            <<",\"fp32_h2d_bytes_per_request\":31360000,\"uint8_h2d_bytes_per_request\":7840000,\"d2h_bytes_per_request\":40000"
            <<",\"read_mode\":"<<quoted(read_mode)<<",\"fuse_input\":"<<(FUSE_INPUT_NORMALIZATION?"true":"false")
            <<",\"conv1_wide\":"<<CONV1_WIDE<<",\"conv1_impl\":"<<CONV1_IMPL
            <<",\"fc_warp32\":"<<(FC_WARP32?"true":"false")<<",\"conv2_impl\":"<<CONV2_IMPL
            <<",\"fuse_conv2_fc\":"<<(FUSE_CONV2_FC?"true":"false")<<",\"conv2_fc_threads\":"<<CONV2_FC_THREADS
            <<",\"fuse_network\":"<<(FUSE_NETWORK?"true":"false")<<",\"fused_threads\":"<<FUSED_THREADS
            <<",\"whole_request_graph\":"<<(FULL_REQUEST_GRAPH?"true":"false")
            <<",\"graph\":true,\"graph_contains_normalization_for_uint8\":true"
            <<",\"timing\":\"CPU steady_clock before opening the IDX file to all predictions back on CPU and every active stream synchronized\""
            <<",\"blocks\":[";
        bool first=true;
        for(auto& block:blocks) {
            if(!first) out<<','; first=false;
            auto sorted=block.samples; std::sort(sorted.begin(),sorted.end());
            const int fast=std::max(1,requests/10);
            const double lowmean=std::accumulate(sorted.begin(),sorted.begin()+fast,0.0)/fast;
            const double median=(sorted[(requests-1)/2]+sorted[requests/2])/2;
            out<<"{\"block\":"<<quoted(block.name)<<",\"input\":"<<quoted(block.path)
                <<",\"pipeline\":"<<(block.pipeline?"true":"false")<<",\"streams\":"<<(block.pipeline?pipeline_streams:1)
                <<",\"warmups_completed\":"<<block.warmups_completed
                <<",\"requests\":"<<requests<<",\"min_ms\":"<<sorted.front()<<",\"median_ms\":"<<median
                <<",\"mean_ms\":"<<std::accumulate(sorted.begin(),sorted.end(),0.0)/requests
                <<",\"fastest10_count\":"<<fast<<",\"fastest10_mean_ms\":"<<lowmean<<'}';
            std::cout<<"RESULT "<<block.name<<" accuracy="<<expected<<"/10000 mismatches=0 median_ms="<<median
                <<" "<<(official?"OFFICIAL_S_ms_per_10000=":"DEV_fastest10_mean_ms=")<<lowmean<<'\n';
        }
        out<<"]}\n"; out.close(); if(!out) throw std::runtime_error("Result write failed");
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"INVALID RUN: "<<e.what()<<'\n';
        if(output_allowed) { std::ofstream out(folder/"failure.json"); out<<"{\"valid\":false,\"error\":"<<quoted(e.what())<<"}\n"; }
        return 1;
    }
}
