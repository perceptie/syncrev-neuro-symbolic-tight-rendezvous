// NumPy's 1.26.4 argpartition tie order is part of the H1 numerical reference.
// Its adapted, header-only selector and BSD license accompany this source.
#include "np_select.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <condition_variable>
#include <thread>
#include <mutex>
#include <functional>
#include <unordered_map>
using Skills = std::array<int,5>;
struct Numeric { template<class T> static bool less(T a,T b){return a<b;} };

// Threads exist only in a process that actually handles a large graph.
class TaskPool {
    std::mutex mu;
    std::condition_variable start,complete;
    int generation=0, remaining=0;
    bool stopped=false;
    std::function<void(int)> job;
    std::vector<std::thread> threads;
public:
    static constexpr int count=4;
    TaskPool(){
        for(int i=1;i<count;++i)threads.emplace_back([this,i]{
            std::unique_lock<std::mutex> lock(mu);
            int seen=0;
            while(true){
                start.wait(lock,[&]{return stopped||seen!=generation;});
                if(stopped)return;
                seen=generation;lock.unlock();job(i);lock.lock();
                if(--remaining==0)complete.notify_one();
            }
        });
    }
    void run(std::function<void(int)> fn){
        {std::lock_guard<std::mutex> lock(mu);job=fn;remaining=count-1;++generation;}
        start.notify_all();fn(0);
        std::unique_lock<std::mutex> lock(mu);complete.wait(lock,[&]{return remaining==0;});job=nullptr;
    }
    ~TaskPool(){
        {std::lock_guard<std::mutex> lock(mu);stopped=true;}
        start.notify_all();for(auto& t:threads)t.join();
    }
};
template<class T> T pair_sum(const T* x,int n){
    if(n<8){T s=0; for(int i=0;i<n;++i)s+=x[i]; return s;}
    if(n>128){int k=(n/2)&~7; return pair_sum(x,k)+pair_sum(x+k,n-k);}
    T p[8];std::copy_n(x,8,p);int j=8;
    for(;j+7<n;j+=8) for(int i=0;i<8;++i)p[i]+=x[j+i];
    T s=((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7]));
    for(;j<n;++j)s+=x[j];return s;
}

// The map distance is deterministic for (observed origin, destination, speed).
// At a shared depot the same supplier ordering often serves many tasks.
// The cache lives for this single call and includes exact ties.
template<class T> bool grouped_idle(const T* a,int stride,const float* task,int tw,float* edge,int ew,
    int focal,int n,int m,const std::vector<int>& cols,const Skills& depth,const Skills& idle_skill,
    const std::vector<Skills>& skill,const std::array<std::vector<npy_intp>,5>& suppliers){
    std::vector<int> group(n),representatives;
    for(int i=0;i<n;++i){
        int g=0;
        for(;g<int(representatives.size());++g){
            int r=representatives[g];
            if(a[i*stride]==a[r*stride] && a[i*stride+1]==a[r*stride+1] && a[i*stride+2]==a[r*stride+2])break;
        }
        if(g==int(representatives.size())){
            if(g==8)return false;
            representatives.push_back(i);
        }
        group[i]=g;
    }
    using Prefix = std::array<std::array<int,4>,5>;
    for(int d:depth)if(d>4)return false;
    std::unordered_map<unsigned,Prefix> cache;
    std::vector<npy_intp> ix(n);std::vector<T> rank(n),wait(n);
    const int ng=representatives.size();
    for(int j:cols){
        T times[8],maxeta=0;
        for(int g=0;g<ng;++g){times[g]=edge[(representatives[g]*m+j)*ew];maxeta=std::max(maxeta,times[g]);}
        unsigned key=0;
        for(int g=0;g<ng;++g){
            unsigned smaller=0;for(int h=0;h<ng;++h)smaller+=times[h]<times[g];
            key=(key<<3)|smaller;
        }
        auto [it,inserted]=cache.try_emplace(key);
        auto& prefix=it->second;
        if(inserted){
            for(int i=0;i<n;++i)rank[i]=i==focal?std::numeric_limits<T>::infinity():times[group[i]];
            for(int k=0;k<5;++k){
                const auto& ids=suppliers[k];int d=std::min<int>(depth[k],ids.size());
                if(!d)continue;
                std::copy(ids.begin(),ids.end(),ix.begin());
                introselect_<Numeric,true,T>(rank.data(),ix.data(),ids.size(),d-1,nullptr,nullptr);
                for(int h=1;h<d;++h){auto id=ix[h];int b=h;while(b && rank[id]<rank[ix[b-1]]){ix[b]=ix[b-1];--b;}ix[b]=id;}
                for(int h=0;h<d;++h)prefix[k][h]=ix[h];
            }
        }
        T own=times[group[focal]],with=own,without=0;
        bool fail0=false,fail1=false,available=true;
        int team[20],size=0;
        for(int k=0;k<5;++k){
            int need0=int(task[j*tw+7+k]),need1=std::max(0,need0-skill[focal][k]);
            available &= idle_skill[k]>=need0;
            int delivered=0,d=std::min<int>(depth[k],suppliers[k].size());
            for(int h=0;h<d && delivered<need0;++h){
                int i=prefix[k][h];if(i==focal)break;
                if(delivered<need1){with=std::max(with,times[group[i]]);team[size++]=i;}
                without=std::max(without,times[group[i]]);delivered+=skill[i][k];
            }
            fail0 |= delivered<need0;fail1 |= delivered<need1;
        }
        T dur=task[j*tw+3],wt=task[j*tw+5],penalty=T(2)*(maxeta+dur+T(1));
        T start=fail1?penalty:with, ew1=start+dur, ew0=(fail0?penalty:without)+dur;
        std::fill(wait.begin(),wait.end(),T(0));
        for(int k=0;k<size;++k)wait[team[k]]=std::max(T(0),start-times[group[team[k]]]);
        float* out=edge+(focal*m+j)*ew;out[8]=ew1;out[9]=ew0;out[10]=wt*(ew0-ew1);
        out[11]=fail1?0:wt/std::max(T(1),ew1);out[12]=start-own+pair_sum(wait.data(),n);
        if(ew>13)out[13]=available;
    }
    return true;
}

template<class T> void compute(const T* a,int stride,const float* task,int tw,float* edge,int ew,
    const uint8_t* legal,int focal,int n,int m,const int* supplied_old,const uint8_t* idle,int geometric){
    const T inf=std::numeric_limits<T>::infinity();
    std::vector<int> old(n,0), cols;
    std::vector<Skills> skill(n), reserved(m,Skills{});
    std::array<std::vector<npy_intp>,5> suppliers;
    std::vector<T> offset(n),rem(n);
    Skills idle_skill{},depth{};
    for(int i=0;i<n;++i){
        if(supplied_old)old[i]=supplied_old[i];
        else for(int j=1;j<m;++j)if(edge[(i*m+j)*ew+3]){old[i]=j;break;}
        rem[i]=a[i*stride+6]; offset[i]=old[i]?rem[i]+task[old[i]*tw+3]:0;
        for(int k=0;k<5;++k){
            int qty=int(a[i*stride+13+k]);skill[i][k]=qty;
            if(!qty)continue;
            suppliers[k].push_back(i);
            if(i!=focal && old[i] && a[i*stride+3]<=0)reserved[old[i]][k]+=qty;
            if(idle?idle[i]:!old[i])idle_skill[k]+=qty;
        }
    }
    for(int j=1;j<m;++j)if(legal[j]){
        cols.push_back(j);
        for(int k=0;k<5;++k)depth[k]=std::max(depth[k],int(task[j*tw+7+k])-reserved[j][k]);
    }
    if(geometric && n>=40 && idle && std::all_of(idle,idle+n,[](auto x){return x!=0;}) &&
       std::all_of(old.begin(),old.end(),[](auto x){return x==0;}) &&
       grouped_idle(a,stride,task,tw,edge,ew,focal,n,m,cols,depth,idle_skill,skill,suppliers))return;
    auto range = [&](int lo,int hi){
    std::vector<T> eta(n),peer(n),wait(n);
    std::vector<uint8_t> chosen(n);
    std::vector<npy_intp> indices(n);
    for(int pos=lo;pos<hi;++pos){
        int j=cols[pos];
        T maxeta=0,last=0;
        for(int i=0;i<n;++i){
            bool same=old[i]==j;
            T arrive=same?rem[i]:T(float(T(edge[(i*m+j)*ew])+offset[i]));
            bool keep=i!=focal && same && a[i*stride+3]<=0;
            chosen[i]=keep;eta[i]=arrive;peer[i]=(keep||i==focal)?inf:arrive;
            maxeta=std::max(maxeta,arrive);if(keep)last=std::max(last,rem[i]);
        }
        const T own=old[focal]==j?T(float(rem[focal])):T(edge[(focal*m+j)*ew]);
        T with=std::max(last,own),without=last;
        bool available=true;
        for(int k=0;k<5;++k){
            int need0=std::max(0,int(task[j*tw+7+k])-reserved[j][k]);
            int need1=std::max(0,need0-skill[focal][k]);
            int cover=idle_skill[k]+reserved[j][k];
            if(old[focal]==j && a[focal*stride+3]<=0)cover+=skill[focal][k];
            available &= cover>=int(task[j*tw+7+k]);
            if(!need0)continue;
            auto &ids=suppliers[k]; int d=std::min<int>(depth[k],ids.size());
            int delivered=0;
            if(d){
                std::copy(ids.begin(),ids.end(),indices.begin());
                introselect_<Numeric,true,T>(peer.data(),indices.data(),ids.size(),d-1,nullptr,nullptr);
                // argpartition returns an unsorted prefix. Stable insertion preserves ties.
                for(int h=1;h<d;++h){auto id=indices[h];int b=h;while(b && peer[id]<peer[indices[b-1]]){indices[b]=indices[b-1];--b;}indices[b]=id;}
                for(int h=0;h<d && delivered<need0;++h){
                    auto id=indices[h];if(!std::isfinite(peer[id]))break;
                    if(delivered<need1){chosen[id]=1;with=std::max(with,peer[id]);}
                    without=std::max(without,peer[id]);delivered+=skill[id][k];
                }
            }
            if(delivered<need0)without=inf;
            if(delivered<need1)with=inf;
        }
        T duration=task[j*tw+3],weight=task[j*tw+5],penalty=T(2)*(maxeta+duration+T(1));
        bool miss=!std::isfinite(with);
        T start=miss?penalty:with,ewith=start+duration,ewithout=(std::isfinite(without)?without:penalty)+duration;
        for(int i=0;i<n;++i)wait[i]=chosen[i]?std::max(T(0),start-eta[i]):0;
        float* out=edge+(focal*m+j)*ew;
        out[8]=ewith;out[9]=ewithout;out[10]=weight*(ewithout-ewith);
        out[11]=miss?0:weight/std::max(T(1),ewith);
        out[12]=std::max(T(0),start-own)+pair_sum(wait.data(),n);
        if(ew>13)out[13]=available;
    }
    };
    int jobs=cols.size();
    if(n*jobs>=11000){
        thread_local TaskPool pool;
        pool.run([&](int i){range(jobs*i/TaskPool::count,jobs*(i+1)/TaskPool::count);});
    } else range(0,jobs);
}

extern "C" void prospective(const void* a,int bits,int stride,const float* t,int tw,float* e,int ew,
 const uint8_t* legal,int focal,int n,int m,const int* old,const uint8_t* idle,int geometric){
    if(bits==32)compute((const float*)a,stride,t,tw,e,ew,legal,focal,n,m,old,idle,geometric);
    else compute((const double*)a,stride,t,tw,e,ew,legal,focal,n,m,old,idle,geometric);
}
