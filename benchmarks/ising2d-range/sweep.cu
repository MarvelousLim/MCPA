#include "mcpa/ising2d_tuning.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace mcpa::ising2d;
static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> T* allocate(size_t n) {
    T* p;
    check(cudaMalloc(&p, n*sizeof(T)));
    return p;
}
struct Population {
    DeviceEngineView d;
    explicit Population(EngineShape s) : d{{allocate<Spin>(spin_bytes(s)),
        allocate<Energy>(s.replicas),allocate<FlipCount>(s.replicas)},
        allocate<PhiloxState>(s.replicas)} {}
    ~Population() {
        cudaFree(d.population.spins);
        cudaFree(d.population.energies);
        cudaFree(d.population.flip_counts);
        cudaFree(d.philox);
    }
};
__global__ void compare(const unsigned char* a,const unsigned char* b,size_t n,int* bad) {
    for(size_t i=blockDim.x*blockIdx.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        if(a[i]!=b[i]) {atomicExch(bad,1); return;}
}
__global__ void fixture(DeviceEngineView d,int L,bool heat) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int x=i%L,y=i/L%L;
    bool defect=x%4==0 && y%2==0;
    d.population.spins[i]=(defect ^ (heat && ((x+y)&1))) ? -1 : 1;
}
void run(int L,int R,int steps) {
    auto s=make_engine_shape(L,R);
    Population initial(s),a(s),b(s);
    check(initialize_philox(initial.d.philox,s,173));

    check(cudaDeviceSynchronize());
    int* bad=allocate<int>(1);
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));check(cudaEventCreate(&stop));
    for(auto dir:{WalkDirection::cooling,WalkDirection::heating}) {
        const bool heating=dir==WalkDirection::heating;
        auto fill=[&](DeviceEngineView dst) {
            auto src=initial.d;
            auto copy=[](void* to,const void* from,size_t n) {
                check(cudaMemcpyAsync(to,from,n,cudaMemcpyDeviceToDevice));
            };
            copy(dst.population.spins,src.population.spins,spin_bytes(s));
            copy(dst.population.energies,src.population.energies,energy_bytes(s));
            copy(dst.philox,src.philox,philox_bytes(s));
        };
        fixture<<<R*s.site_count/256,256>>>(initial.d,L,heating);
        check(compute_energies(initial.d.population,s));
        std::vector<Energy> E(R);
        check(cudaMemcpy(E.data(),initial.d.population.energies,energy_bytes(s),cudaMemcpyDeviceToHost));
        const Energy expected=heating?s.site_count:-s.site_count;
        for(auto e:E) if(e!=expected) throw std::runtime_error("invalid initial energy");
        const Energy bound=expected+(heating?-1:1);
        EquilibrationPlan ref(a.d,s,steps,bound,dir,"reference");
        EquilibrationPlan selected(b.d,s,steps,bound,dir,"auto");
        if(selected.trial_replicas()) throw std::runtime_error("unexpected tuning");
        auto timed=[&](DeviceEngineView dst,const EquilibrationPlan& plan) {
            fill(dst);
            check(cudaEventRecord(start));
            check(plan.run(dst,bound));
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            return ms;
        };
        auto verify=[&]{
            check(cudaMemset(bad,0,sizeof(int)));
            auto equal=[&](const void* x,const void* y,size_t bytes) {
                compare<<<256,256>>>(static_cast<const unsigned char*>(x),
                                    static_cast<const unsigned char*>(y),bytes,bad);
                check(cudaPeekAtLastError());
            };
            equal(a.d.population.spins,b.d.population.spins,spin_bytes(s));
            equal(a.d.population.energies,b.d.population.energies,energy_bytes(s));
            equal(a.d.population.flip_counts,b.d.population.flip_counts,flip_count_bytes(s));
            equal(a.d.philox,b.d.philox,philox_bytes(s));
            int error;
            check(cudaMemcpy(&error,bad,sizeof(int),cudaMemcpyDeviceToHost));
            if(error) throw std::runtime_error("trajectory mismatch");
        };
        timed(a.d,ref);timed(b.d,selected);verify();
        for(int i=0;i<3;i++) {
            float x,y;
            if(i%2==0) {x=timed(a.d,ref);y=timed(b.d,selected);}
            else {y=timed(b.d,selected);x=timed(a.d,ref);}
            verify();
            std::vector<FlipCount> counts(R);
            check(cudaMemcpy(counts.data(),b.d.population.flip_counts,flip_count_bytes(s),cudaMemcpyDeviceToHost));
            FlipCount accepted=0;for(auto n:counts)accepted+=n;
            std::cout<<L<<','<<R<<','<<steps<<','<<heating<<','<<selected.group_size()<<','<<i<<','
                     <<x<<','<<y<<','<<double(accepted)/(double(R)*s.site_count*steps)<<std::endl;
        }
    }
    check(cudaEventDestroy(start));check(cudaEventDestroy(stop));check(cudaFree(bad));
}
int main() try {
    std::cout<<"L,R,sweeps,heat,group,round,reference_ms,auto_ms,acceptance\n";
    for(int R:{4096,131072}) for(int L:{4,8,16,32,64,100,128,192}) {
        if(R>4096 && L>32) continue;
        for(int steps:{1,10,100}) {
            if(1LL*R*L*L*steps>1600000000) continue;
            run(L,R,steps);
        }
    }
    for(int steps:{1,10,100}) run(100,256,steps);
} catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
