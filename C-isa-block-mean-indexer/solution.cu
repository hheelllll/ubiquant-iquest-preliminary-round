#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cooperative_groups.h>
#include <mma.h>
#include <stdint.h>

namespace isa {
namespace wm = nvcuda::wmma;
using bf16 = __nv_bfloat16;
using Key = unsigned short;
constexpr int D=128,H=8,Keep=512,Suffix=32,Tokens=2176;
constexpr int PM=64,PN=128,PK=32,PS=40;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int s=16;s;s>>=1) v+=__shfl_xor_sync(0xffffffff,v,s);
    return v;
}

__constant__ float frequencies[32]={1.0000000000e+00f,7.4989420933e-01f,5.6234132519e-01f,4.2169650343e-01f,3.1622776602e-01f,2.3713737057e-01f,1.7782794100e-01f,1.3335214322e-01f,1.0000000000e-01f,7.4989420933e-02f,5.6234132519e-02f,4.2169650343e-02f,3.1622776602e-02f,2.3713737057e-02f,1.7782794100e-02f,1.3335214322e-02f,1.0000000000e-02f,7.4989420933e-03f,5.6234132519e-03f,4.2169650343e-03f,3.1622776602e-03f,2.3713737057e-03f,1.7782794100e-03f,1.3335214322e-03f,1.0000000000e-03f,7.4989420933e-04f,5.6234132519e-04f,4.2169650343e-04f,3.1622776602e-04f,2.3713737057e-04f,1.7782794100e-04f,1.3335214322e-04f};
__global__ void angles(float2 *rot,int tq,int tc,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*32) return;
    int j=i/32, ch=i%32;
    float freq=frequencies[ch];
    int pos=j<tq ? tc+j : (j-tq)*4;
    float sn,cs;
    __sincosf(pos*freq,&sn,&cs);
    rot[i]=make_float2(cs,sn);
}
__global__ void emit_all(int *out,int tq,int tc) {
    int row=blockIdx.x,p=tc+row%tq;
    for(int i=threadIdx.x;i<Tokens;i+=blockDim.x)
        out[(size_t)row*Tokens+i]=i<=p?i:-1;
}

__device__ __forceinline__ void copy16(bf16 *dst,const bf16 *src,bool valid) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                 "r"(addr),"l"(src),"r"(valid?16:0));
}
__device__ __forceinline__ void block_key(bf16 *dst,const bf16 *cache,const float *new_key,
        const bf16 *norm,const float2 *rot,int key,int tc,int swizzle=0) {
    int lane=threadIdx.x&31, col=lane*4, row=key*4;
    float v[4]={};
    #pragma unroll
    for(int j=0;j<4;j++) {
        if(row+j<tc) {
            uint2 packed=*reinterpret_cast<const uint2 *>(cache+(size_t)(row+j)*D+col);
            const __nv_bfloat162 *pairs=reinterpret_cast<const __nv_bfloat162 *>(&packed);
            float2 a=__bfloat1622float2(pairs[0]),b=__bfloat1622float2(pairs[1]);
            v[0]+=a.x;v[1]+=a.y;v[2]+=b.x;v[3]+=b.y;
        } else {
            float4 a=*reinterpret_cast<const float4 *>(new_key+(size_t)(row+j-tc)*D+col);
            v[0]+=a.x;v[1]+=a.y;v[2]+=a.z;v[3]+=a.w;
        }
    }
    float sq=0.f;
    #pragma unroll
    for(int j=0;j<4;j++) {
        v[j]=__bfloat162float(__float2bfloat16_rn(v[j]*0.25f));sq=fmaf(v[j],v[j],sq);
    }
    float inv=rsqrtf(warp_sum(sq)/D+1.e-5f);
    #pragma unroll
    for(int j=0;j<4;j++) v[j]=(v[j]*inv)*__bfloat162float(norm[col+j]);
    #pragma unroll
    for(int j=0;j<4;j++) {
        float peer=__shfl_xor_sync(0xffffffff,v[j],8);
        if(col<64) {
            float2 ang=rot[key*32+(col+j)%32];
            v[j]=fmaf(col<32?-peer:peer,ang.y,v[j]*ang.x);
        }
    }
    __nv_bfloat162 packed[2]={__floats2bfloat162_rn(v[0],v[1]),__floats2bfloat162_rn(v[2],v[3])};
    *reinterpret_cast<uint2 *>(dst+(col^swizzle))=*reinterpret_cast<uint2 *>(packed);
}

__global__ void prepare_keys(const bf16 *cache,const float *new_key,const bf16 *norm,
        const float2 *rot,bf16 *keys,int tq,int tc,int valid,int stride) {
    int b=blockIdx.y,key=blockIdx.x*4+threadIdx.x/32;
    if(key<valid)
        block_key(keys+((size_t)b*stride+key)*D,cache+(size_t)b*tc*D,new_key+(size_t)b*tq*D,
                  norm,rot+tq*32,key,tc);
}

// Load four 8x8 b16 matrices. Rows are XOR-swizzled in groups of eight
// channels; each ldmatrix address denotes the start of a sixteen-byte row.
template<int LD>
__device__ __forceinline__ void load_quad(unsigned (&f)[4],const bf16 *s,int row,int k) {
    int lane=threadIdx.x%32;
    int r=row+(lane&7)+((lane>>3)&1)*8;
    int ch=(k+(lane>>4)*8)^((r&7)*8);
    unsigned a=(unsigned)__cvta_generic_to_shared(s+r*LD+ch);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 :"=r"(f[0]),"=r"(f[1]),"=r"(f[2]),"=r"(f[3]):"r"(a));
}
__device__ __forceinline__ void product(float (&c)[4],const unsigned (&a)[4],unsigned b0,unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}


struct __align__(128) Stage64 {
    bf16 a[64*64], b[128*64];
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ unsigned long long desc64(const bf16 *p) {
    unsigned addr=(unsigned)__cvta_generic_to_shared(p);
    return ((addr&0x3ffffu)>>4) | (1ull<<16) | (64ull<<32)
           | ((unsigned long long)((addr>>7)&7u)<<49) | (1ull<<62);
}
#endif

__device__ __forceinline__ void stage_product(const Stage64 &sm,float (&acc)[16][4]) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    unsigned long long ad=desc64(sm.a), bd=desc64(sm.b);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
    #pragma unroll
    for(int d=0;d<64;d+=16) {
        asm volatile("{ .reg .pred p; setp.eq.u32 p, 0, 0; "
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0; }"
            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
              "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
              "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]),
              "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
              "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]),
              "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]),
              "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]),
              "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3]),
              "+f"(acc[8][0]), "+f"(acc[8][1]), "+f"(acc[8][2]), "+f"(acc[8][3]),
              "+f"(acc[9][0]), "+f"(acc[9][1]), "+f"(acc[9][2]), "+f"(acc[9][3]),
              "+f"(acc[10][0]), "+f"(acc[10][1]), "+f"(acc[10][2]), "+f"(acc[10][3]),
              "+f"(acc[11][0]), "+f"(acc[11][1]), "+f"(acc[11][2]), "+f"(acc[11][3]),
              "+f"(acc[12][0]), "+f"(acc[12][1]), "+f"(acc[12][2]), "+f"(acc[12][3]),
              "+f"(acc[13][0]), "+f"(acc[13][1]), "+f"(acc[13][2]), "+f"(acc[13][3]),
              "+f"(acc[14][0]), "+f"(acc[14][1]), "+f"(acc[14][2]), "+f"(acc[14][3]),
              "+f"(acc[15][0]), "+f"(acc[15][1]), "+f"(acc[15][2]), "+f"(acc[15][3])
            : "l"(ad+(unsigned)(d/8)), "l"(bd+(unsigned)(d/8)) : "memory");
    }
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;":::"memory");
#else
    int warp=threadIdx.x/32;
    #pragma unroll
    for(int k=0;k<64;k+=16) {
        unsigned af[4];load_quad<64>(af,sm.a,warp*16,k);
        #pragma unroll
        for(int j=0;j<8;j++) {
            unsigned bf[4];load_quad<64>(bf,sm.b,j*16,k);
            product(acc[2*j],af,bf[0],bf[2]);product(acc[2*j+1],af,bf[1],bf[3]);
        }
    }
#endif
}

template<int Rows>
__device__ __forceinline__ void copy64(bf16 *p,const bf16 *src,int base,int extent,int k,int ld) {
    #pragma unroll
    for(int i=threadIdx.x;i<Rows*8;i+=128) {
        int r=i/8,ch=i%8*8;
        bool legal=base+r<extent;
        int row=legal?base+r:0;
        copy16(p+r*64+(ch^((r&7)*8)),src+(size_t)row*ld+k+ch,legal);
    }
}

template<bool Project,bool Queries=false>
__global__ __launch_bounds__(128) void tensor_product(const bf16 *left,const bf16 *right,
        bf16 *qt,float *new_key,Key *scores,const bf16 *norm,const float2 *rot,
        int tq,int tc,int hidden,int keys,int stride) {
    __shared__ Stage64 sm[2];
    int batch=blockIdx.z, tid=threadIdx.x, lane=tid%32,warp=tid/32;
    int m, n, extent, ld;
    if constexpr(Project) {
        m=blockIdx.y*64; n=blockIdx.x*128;
        extent=Queries?tq:max(0,4*keys-tc);ld=hidden;
        if(m>=extent || (Queries && m+63+tc<Tokens)) return;
        left+=(size_t)batch*tq*hidden;right+=(size_t)n*hidden;
    } else {
        // Group nearby query tiles so the same key panels remain in L2.
        int nq=(tq*H+63)/64, nk=(keys+127)/128, tile=blockIdx.x;
        int qgroup=tile/(8*nk)*8;
        int height=min(8,nq-qgroup), within=tile%(8*nk);
        m=(qgroup+within%height)*64;n=within/height*128;
        extent=tq*H;ld=D;
        int last=min(tq-1,(m+63)/H);
        if(tc+last<Tokens || n>=(tc+last)/4+1-Suffix) return;
        left+=(size_t)batch*tq*H*D;
        right+=(size_t)batch*stride*D+(size_t)n*D;
    }
    int key_rows=Project?128:keys-n;
    copy64<64>(sm[0].a,left,m,extent,0,ld);
    copy64<128>(sm[0].b,right,0,key_rows,0,ld);
    asm volatile("cp.async.commit_group;":::"memory");
    float acc[16][4]={};
    for(int k=0;k<ld;k+=64) {
        int slot=(k/64)&1;
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(k+64<ld) {
            copy64<64>(sm[slot^1].a,left,m,extent,k+64,ld);
            copy64<128>(sm[slot^1].b,right,0,key_rows,k+64,ld);
            asm volatile("cp.async.commit_group;":::"memory");
        }
        stage_product(sm[slot],acc);
    }
    int local_col=(lane%4)*2;
    #pragma unroll
    for(int half=0;half<2;half++) {
        int r=m+warp*16+(lane/4)+half*8;
        if constexpr(Project && Queries) {
            float sum=0.f;
            #pragma unroll
            for(int g=0;g<16;g++) {
                sum=fmaf(acc[g][2*half],acc[g][2*half],sum);
                sum=fmaf(acc[g][2*half+1],acc[g][2*half+1],sum);
            }
            sum+=__shfl_xor_sync(0xffffffff,sum,1);
            sum+=__shfl_xor_sync(0xffffffff,sum,2);
            float inv=rsqrtf(sum/D+1e-5f);
            #pragma unroll
            for(int g=0;g<16;g++) {
                float2 wt=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm+8*g+local_col));
                acc[g][2*half]=(acc[g][2*half]*inv)*wt.x;
                acc[g][2*half+1]=(acc[g][2*half+1]*inv)*wt.y;
            }
            if(r<tq && r+tc>=Tokens) {
                bf16 *dst=qt+(((size_t)batch*tq+r)*H+n/D)*D;
                #pragma unroll
                for(int g=0;g<4;g++) {
                    #pragma unroll
                    for(int pc=0;pc<2;pc++) {
                        float2 ang=rot[r*32+g*8+local_col+pc];
                        float x=acc[g][2*half+pc],y=acc[g+4][2*half+pc];
                        acc[g][2*half+pc]=fmaf(-y,ang.y,x*ang.x);
                        acc[g+4][2*half+pc]=fmaf(x,ang.y,y*ang.x);
                    }
                }
                #pragma unroll
                for(int g=0;g<16;g++)
                    *reinterpret_cast<__nv_bfloat162*>(dst+8*g+local_col)=
                        __floats2bfloat162_rn(acc[g][2*half],acc[g][2*half+1]);
            }
        } else if constexpr(Project) {
            if(r<extent) {
                float *dst=new_key+((size_t)batch*tq+r)*D;
                #pragma unroll
                for(int g=0;g<16;g++) {
                    *reinterpret_cast<float2*>(dst+8*g+local_col)=
                        make_float2(acc[g][2*half],acc[g][2*half+1]);
                }
            }
        } else {
            int q=(m+warp*16+half*8)/H;
            #pragma unroll
            for(int g=0;g<16;g++) {
                float x=fmaxf(acc[g][2*half],0.f),y=fmaxf(acc[g][2*half+1],0.f);
                #pragma unroll
                for(int shift=4;shift<=16;shift*=2) {
                    x+=__shfl_xor_sync(0xffffffff,x,shift);
                    y+=__shfl_xor_sync(0xffffffff,y,shift);
                }
                int col=n+g*8+local_col;
                if(lane<4 && q<tq && col<keys)
                    *reinterpret_cast<__nv_bfloat162*>(scores+((size_t)batch*tq+q)*stride+col)=
                        __floats2bfloat162_rn(x,y);
            }
        }
    }
}


// Each half warp reads an entire 128-channel cache row with one vector
// load; the two halves exchange their contributions to the four-token mean.
__device__ __forceinline__ void cached_key(bf16 *dst,const bf16 *cache,const bf16 *weight,
                                            const float2 *rot,int key,int swizzle) {
    int lane=threadIdx.x&31, high=lane/16;
    int first_col=(lane&15)*8, col=first_col+high*4;
    const bf16 *src=cache+((size_t)key*4+high)*D+first_col;
    uint4 p=*reinterpret_cast<const uint4*>(src);
    uint4 v=*reinterpret_cast<const uint4*>(src+2*D);
    const unsigned *ap=reinterpret_cast<const unsigned*>(&p);
    const unsigned *bp=reinterpret_cast<const unsigned*>(&v);
    float partial[8], x[4],sq=0.f;
    #pragma unroll
    for(int i=0;i<4;i++) {
        partial[2*i]=__uint_as_float(ap[i]<<16)+__uint_as_float(bp[i]<<16);
        partial[2*i+1]=__uint_as_float(ap[i]&0xffff0000u)+__uint_as_float(bp[i]&0xffff0000u);
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        float kept=high?partial[i+4]:partial[i];
        float send=high?partial[i]:partial[i+4];
        float total=kept+__shfl_xor_sync(0xffffffff,send,16);
        x[i]=__bfloat162float(__float2bfloat16_rn(total*.25f));
        sq=fmaf(x[i],x[i],sq);
    }
    float inv=rsqrtf(warp_sum(sq)/D+1.e-5f);
    uint2 wb=*reinterpret_cast<const uint2*>(weight+col);
    const __nv_bfloat162 *pair=reinterpret_cast<const __nv_bfloat162*>(&wb);
    #pragma unroll
    for(int j=0;j<2;j++) {
        float2 w=__bfloat1622float2(pair[j]);
        x[2*j]=(x[2*j]*inv)*w.x;x[2*j+1]=(x[2*j+1]*inv)*w.y;
    }
    #pragma unroll
    for(int j=0;j<4;j++) {
        float peer=__shfl_xor_sync(0xffffffff,x[j],4);
        if(col<64) {
            float2 angle=rot[key*32+(col+j)%32];
            x[j]=fmaf(col<32?-peer:peer,angle.y,x[j]*angle.x);
        }
    }
    __nv_bfloat162 pack[2]={__floats2bfloat162_rn(x[0],x[1]),__floats2bfloat162_rn(x[2],x[3])};
    *reinterpret_cast<uint2*>(dst+(col^swizzle))=*reinterpret_cast<uint2*>(pack);
}
template<int Rows>
__device__ __forceinline__ void copy_score_tile(bf16 *sm,const bf16 *input,int first,int extent) {
    #pragma unroll
    for(int i=threadIdx.x;i<Rows*(D/8);i+=256) {
        int r=i/16,ch=(i%16)*8;
        bool live=first+r<extent;
        int src=live?first+r:0;
        copy16(sm+r*D+(ch^((r&7)*8)),input+(size_t)src*D+ch,live);
    }
}

// Each 16x64 warp tile produces two query rows. Its eight head scores
// stay in registers until the ReLU sum, so no 64x128 FP32 scratch is needed.
template<bool Decode>
__global__ __launch_bounds__(256) void fused_scores(const bf16 *qt,const bf16 *kt,
        const bf16 *cache,const float *new_key,const bf16 *norm,const float2 *rot,
        Key *scores,int tq,int tc,int valid,int stride) {
    __shared__ __align__(32) bf16 a[64*D], b[128*D];
    int batch=blockIdx.z, baseq=blockIdx.y*64, basek=blockIdx.x*128;
    int last=min(tq-1,(baseq+63)/H);
    if(tc+last<Tokens || basek>=(tc+last)/4+1-Suffix) return;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    copy_score_tile<64>(a,qt+(size_t)batch*tq*H*D,baseq,tq*H);
    if constexpr(!Decode) {
        copy_score_tile<128>(b,kt+(size_t)batch*stride*D,basek,valid);
    }
    asm volatile("cp.async.commit_group;":::"memory");
    if constexpr(Decode) {
        #pragma unroll 2
        for(int r=warp;r<128;r+=8) {
            if(basek+r<valid)
                cached_key(b+r*D,cache+(size_t)batch*tc*D,norm,rot+tq*32,basek+r,(r&7)*8);
            else
                *reinterpret_cast<uint2 *>(b+r*D+lane*4)=make_uint2(0,0);
        }
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    float accum[8][4]={};
    #pragma unroll
    for(int k=0;k<D;k+=16) {
        unsigned af[4];
        load_quad<D>(af,a,(warp/2)*16,k);
        #pragma unroll
        for(int g=0;g<4;g++) {
            unsigned bf[4];
            load_quad<D>(bf,b,(warp%2)*64+g*16,k);
            product(accum[g*2],af,bf[0],bf[2]);
            product(accum[g*2+1],af,bf[1],bf[3]);
        }
    }
    #pragma unroll
    for(int g=0;g<8;g++) {
        #pragma unroll
        for(int query=0;query<2;query++) {
            float lo=fmaxf(accum[g][2*query],0.f);
            float hi=fmaxf(accum[g][2*query+1],0.f);
            #pragma unroll
            for(int step=4;step<=16;step*=2) {
                lo+=__shfl_xor_sync(0xffffffff,lo,step);
                hi+=__shfl_xor_sync(0xffffffff,hi,step);
            }
            int q=(baseq+(warp/2)*16)/H+query;
            int col=basek+(warp%2)*64+g*8+(lane%4)*2;
            if(lane<4 && q<tq && col<valid) {
                __nv_bfloat162 pair=__floats2bfloat162_rn(lo,hi);
                *reinterpret_cast<__nv_bfloat162 *>(scores+((size_t)batch*tq+q)*stride+col)=pair;
            }
        }
    }
}


// For eight-query decode each warp owns eight keys and scores them against
// all 64 query heads. A four-lane subgroup owns a complete key vector.
// Its 32-channel strips place the two 32-channel RoPE partners in one lane.
__device__ __forceinline__ uint4 stream16(const bf16 *p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}
__device__ __forceinline__ unsigned fpair(float x,float y) {
    __nv_bfloat162 bv=__floats2bfloat162_rn(x,y);
    return *reinterpret_cast<unsigned*>(&bv);
}
__device__ __forceinline__ float2 fp_unpack(unsigned v) {
    return make_float2(__uint_as_float(v<<16),__uint_as_float(v&0xffff0000u));
}
__device__ __forceinline__ uint4 mean8(const bf16 *ptr,bool valid,float &sq) {
    uint4 a=make_uint4(0,0,0,0),b=a,c=a,d=a,out;
    if(valid){a=stream16(ptr);b=stream16(ptr+D);c=stream16(ptr+2*D);d=stream16(ptr+3*D);}
    #pragma unroll
    for(int j=0;j<4;j++) {
        float2 x=fp_unpack(reinterpret_cast<unsigned*>(&a)[j]);
        float2 y=fp_unpack(reinterpret_cast<unsigned*>(&b)[j]);
        float2 z=fp_unpack(reinterpret_cast<unsigned*>(&c)[j]);
        float2 w=fp_unpack(reinterpret_cast<unsigned*>(&d)[j]);
        // Same FP32 ordering as the accepted decode path. Mean rounding is
        // mandatory and occurs before either normalization or weighting.
        unsigned pair=fpair(((x.x+z.x)+(y.x+w.x))*.25f,((x.y+z.y)+(y.y+w.y))*.25f);
        reinterpret_cast<unsigned*>(&out)[j]=pair;
        float2 v=fp_unpack(pair);
        sq=fmaf(v.x,v.x,sq);sq=fmaf(v.y,v.y,sq);
    }
    return out;
}
__device__ __forceinline__ void decode_bfragment(const bf16 *tile,int k,unsigned &b0,unsigned &b1) {
    int lane=threadIdx.x%32,r=lane%8;
    int ch=(k+((lane/8)%2)*8)^((r%8)*8);
    unsigned addr=(unsigned)__cvta_generic_to_shared(tile+r*D+ch);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 :"=r"(b0),"=r"(b1):"r"(addr));
}
template<bool BitPlanes=false>
__global__ __launch_bounds__(256,2) void factorized_decode(const bf16 *qt,const bf16 *cache,
        const bf16 *weight,const float2 *rot,Key *scores,int tc,int keys,int stride) {
    int tid=threadIdx.x,warp=tid/32,lane=tid%32,batch=blockIdx.y,begin=blockIdx.x*64;
    int local=warp*8+lane/4,key=begin+local,ch=(lane%4)*8;
    __shared__ __align__(32) bf16 qs[64*D],ks[64*D];
    // The head reduction has replicated each pair over eight lane groups.
    // Each group extracts two score bits and packs all eight keys of its warp.
    __shared__ __align__(16) unsigned char planes[BitPlanes?8:1][16][8];
    copy_score_tile<64>(qs,qt+(size_t)batch*64*D,0,64);
    asm volatile("cp.async.commit_group;":::"memory");
    bool valid=key<keys;
    // Clamp the source of an inactive lane to avoid even constructing an
    // out-of-range pointer at the last cache boundary.
    const bf16 *raw=cache+((size_t)batch*tc+(valid?key:0)*4)*D+ch;
    float sq=0.f;
    uint4 lo=mean8(raw,valid,sq),hi=mean8(raw+32,valid,sq);
    uint4 wlo=*reinterpret_cast<const uint4*>(weight+ch);
    uint4 whi=*reinterpret_cast<const uint4*>(weight+32+ch);
    #pragma unroll
    for(int j=0;j<4;j++){
        float2 x=fp_unpack(reinterpret_cast<unsigned*>(&lo)[j]);
        float2 y=fp_unpack(reinterpret_cast<unsigned*>(&hi)[j]);
        float2 wx=fp_unpack(reinterpret_cast<unsigned*>(&wlo)[j]);
        float2 wy=fp_unpack(reinterpret_cast<unsigned*>(&whi)[j]);
        float4 angle=*reinterpret_cast<const float4*>(rot+((size_t)(valid?key:0))*32+ch+2*j);
        x.x*=wx.x;x.y*=wx.y;y.x*=wy.x;y.y*=wy.y;
        unsigned l=fpair(fmaf(-y.x,angle.y,x.x*angle.x),fmaf(-y.y,angle.w,x.y*angle.z));
        unsigned h=fpair(fmaf(x.x,angle.y,y.x*angle.x),fmaf(x.y,angle.w,y.y*angle.z));
        reinterpret_cast<unsigned*>(&lo)[j]=l;reinterpret_cast<unsigned*>(&hi)[j]=h;
    }
    int sw=(local%8)*8,offset=local*D;
    *reinterpret_cast<uint4*>(ks+offset+(ch^sw))=lo;
    *reinterpret_cast<uint4*>(ks+offset+((ch+32)^sw))=hi;
    // In unrotated dimensions Q already includes the signed key weights.
    // Store the required rounded mean directly, with no second conversion.
    *reinterpret_cast<uint4*>(ks+offset+((ch+64)^sw))=mean8(raw+64,valid,sq);
    *reinterpret_cast<uint4*>(ks+offset+((ch+96)^sw))=mean8(raw+96,valid,sq);
    sq+=__shfl_xor_sync(0xffffffff,sq,1,4);
    sq+=__shfl_xor_sync(0xffffffff,sq,2,4);
    float inv=rsqrtf(sq/D+1.e-5f);
    // A positive key normalization scale commutes with ReLU and all eight
    // head contributions. Broadcast just one inverse per output key.
    float s0=__shfl_sync(0xffffffff,inv,(lane%4)*8);
    float s1=__shfl_sync(0xffffffff,inv,(lane%4)*8+4);
    asm volatile("cp.async.wait_group 0;":::"memory");
    __syncthreads();
    float accum[4][4]={};
    #pragma unroll
    for(int k=0;k<D;k+=16) {
        unsigned b0,b1;
        decode_bfragment(ks+warp*8*D,k,b0,b1);
        #pragma unroll
        for(int m=0;m<4;m++){
            unsigned af[4];load_quad<D>(af,qs,m*16,k);product(accum[m],af,b0,b1);
        }
    }
    #pragma unroll
    for(int m=0;m<4;m++){
        #pragma unroll
        for(int r=0;r<2;r++){
            float x=fmaxf(0.f,accum[m][2*r]),y=fmaxf(0.f,accum[m][2*r+1]);
            #pragma unroll
            for(int delta=4;delta<=16;delta*=2) {
                x+=__shfl_xor_sync(0xffffffff,x,delta);y+=__shfl_xor_sync(0xffffffff,y,delta);
            }
            if constexpr(BitPlanes) {
                unsigned pair=fpair(x*s0,y*s1);
                pair=__shfl_sync(0xffffffff,pair,lane&3);
                int bit=lane>>2,sub=lane&3;
                unsigned bits=(((pair>>bit)&0x101u)|(((pair>>(16+bit))&0x101u)<<1))<<(2*sub);
                bits|=__shfl_xor_sync(0xffffffff,bits,1,4);
                bits|=__shfl_xor_sync(0xffffffff,bits,2,4);
                if(sub==0) {
                    planes[m*2+r][bit][warp]=(unsigned char)bits;
                    planes[m*2+r][bit+8][warp]=(unsigned char)(bits>>8);
                }
            } else {
                int col=begin+warp*8+(lane%4)*2;
                if(lane<4 && col<keys) *reinterpret_cast<__nv_bfloat162*>(
                    scores+((size_t)batch*8+m*2+r)*stride+col)=__floats2bfloat162_rn(x*s0,y*s1);
            }
        }
    }
    if constexpr(BitPlanes) {
        __syncthreads();
        size_t tile=(size_t)batch*(stride/64)+blockIdx.x;
        reinterpret_cast<unsigned*>(scores)[tile*256+tid]=reinterpret_cast<const unsigned*>(planes)[tid];
    }
}
// Decode batches have few queries and a large projection reduction. Divide
// that reduction among twelve independent CTAs with a fixed-order FP32 merge.
__global__ void project_split(const bf16 *x,const bf16 *weight,float *partial,
                              int rows,int hidden) {
    int warp=threadIdx.x/32;
    int m=blockIdx.y*16,n=blockIdx.x*64+16*warp;
    int lo=blockIdx.z*256;
    wm::fragment<wm::accumulator,16,16,16,float> c;
    wm::fill_fragment(c,0.f);
    #pragma unroll
    for(int d=0;d<256;d+=16) {
        wm::fragment<wm::matrix_a,16,16,16,bf16,wm::row_major> af;
        wm::fragment<wm::matrix_b,16,16,16,bf16,wm::col_major> bf;
        wm::load_matrix_sync(af,x+(size_t)m*hidden+lo+d,hidden);
        wm::load_matrix_sync(bf,weight+(size_t)n*hidden+lo+d,hidden);
        wm::mma_sync(c,af,bf,c);
    }
    wm::store_matrix_sync(partial+((size_t)blockIdx.z*rows+m)*H*D+n,c,H*D,wm::mem_row_major);
}
__global__ void merge_query(const float *partial,const bf16 *norm,const float2 *rot,
                            bf16 *qt,int rows,int tq,int parts) {
    int qh=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31;
    if(qh>=rows*H) return;
    float v[4]={};
    for(int s=0;s<parts;s++) {
        const float *p=partial+((size_t)s*rows*H+qh)*D;
        #pragma unroll
        for(int i=0;i<4;i++) v[i]+=p[32*i+lane];
    }
    float sq=0.f;
    #pragma unroll
    for(int i=0;i<4;i++) sq=fmaf(v[i],v[i],sq);
    float inv=rsqrtf(warp_sum(sq)/D+1.e-5f);
    #pragma unroll
    for(int i=0;i<4;i++) v[i]=(v[i]*inv)*__bfloat162float(norm[i*32+lane]);
    float2 ang=rot[((qh/H)%tq)*32+lane];
    float l=v[0],h=v[1];
    v[0]=fmaf(-h,ang.y,l*ang.x);v[1]=fmaf(l,ang.y,h*ang.x);
    #pragma unroll
    for(int i=0;i<4;i++) qt[(size_t)qh*D+i*32+lane]=__float2bfloat16_rn(v[i]);
}
__device__ __forceinline__ void half_product(const Stage64 &sm,float (&acc)[8][4]) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    unsigned long long ad=desc64(sm.a), bd=desc64(sm.b);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
    #pragma unroll
    for(int d=0;d<64;d+=16) {
        asm volatile("{ .reg .pred p; setp.eq.u32 p, 0, 0; "
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0; }"
            : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
              "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
              "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]),
              "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
              "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]),
              "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]),
              "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]),
              "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
            : "l"(ad+(unsigned)(d/8)), "l"(bd+(unsigned)(d/8)) : "memory");
    }
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;":::"memory");
#else
    int warp=threadIdx.x/32;
    #pragma unroll
    for(int k=0;k<64;k+=16) {
        unsigned af[4];load_quad<64>(af,sm.a,warp*16,k);
        #pragma unroll
        for(int j=0;j<4;j++) {
            unsigned bf[4];load_quad<64>(bf,sm.b,j*16,k);
            product(acc[2*j],af,bf[0],bf[2]);product(acc[2*j+1],af,bf[1],bf[3]);
        }
    }
#endif
}

#if CUDART_VERSION >= 12000
// The original short-decode path adds 12 independent 256-channel FP32
// partials in order. Eight CTAs share that exact partition: rank r computes
// partial r at full width, then ranks 2j and 2j+1 split the columns of
// partial 8+j. All eight CTAs do the same amount of matrix arithmetic.
using ClusterMapEncoder=decltype(&cuTensorMapEncodeTiled);
static ClusterMapEncoder cluster_encoder() {
    static ClusterMapEncoder fn=[]() {
        void *entry=nullptr;
#if CUDART_VERSION>=12060
        auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault);
#else
        auto rc=cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&entry,cudaEnableDefault);
#endif
        return rc==cudaSuccess?reinterpret_cast<ClusterMapEncoder>(entry):nullptr;
    }();
    return fn;
}
static bool cluster_map(CUtensorMap &map,const bf16 *src,int rows,int cols,int block_rows) {
    cuuint64_t dims[2]={(cuuint64_t)cols,(cuuint64_t)rows},stride[1]={(cuuint64_t)cols*2};
    cuuint32_t box[2]={64,(cuuint32_t)block_rows},steps[2]={1,1};
    auto encode=cluster_encoder();
    return encode && encode(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<bf16*>(src),
        dims,stride,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}
__device__ __forceinline__ void tensor_copy(bf16 *dst,const CUtensorMap *src,int k,int row,unsigned bar) {
#if __CUDA_ARCH__>=900
    unsigned adr=(unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1,{%2,%3}], [%4];"::"r"(adr),"l"(src),"r"(k),"r"(row),"r"(bar):"memory");
#endif
}
__device__ __forceinline__ void issue_q_stage(Stage64 &s,const CUtensorMap *xm,
        const CUtensorMap *wm128,const CUtensorMap *wm64,unsigned bar,int rank,int row,int head,int p) {
#if __CUDA_ARCH__>=900
    bool extra=p>=4;
    int part=extra?8+rank/2:rank;
    int k=part*256+(p%4)*64;
    unsigned bytes=(64+(extra?64:128))*64*sizeof(bf16);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(bytes):"memory");
    tensor_copy(s.a,xm,k,row,bar);
    tensor_copy(s.b,extra?wm64:wm128,k,head*D+(extra?(rank%2)*64:0),bar);
#endif
}
__global__ __launch_bounds__(128) void clustered_query(const __grid_constant__ CUtensorMap xm,
        const __grid_constant__ CUtensorMap wm128,const __grid_constant__ CUtensorMap wm64,
        const bf16 *norm,const bf16 *knorm,bf16 *qt,float2 *rot,int tq,int tc,int count) {
#if __CUDA_ARCH__>=900
    auto cluster=cooperative_groups::this_cluster();
    int rank=cluster.block_rank(),cid=blockIdx.x/8,head=cid%H,m=64*(cid/H);
    int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    extern __shared__ __align__(1024) unsigned char payload[];
    Stage64 *panels=reinterpret_cast<Stage64*>(payload);
    __shared__ __align__(8) unsigned long long ready[3];
    unsigned bar=(unsigned)__cvta_generic_to_shared(ready);
    if(!tid) {
        #pragma unroll
        for(int i=0;i<3;i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar+8*i):"memory");
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        #pragma unroll
        for(int i=0;i<3;i++) issue_q_stage(panels[i],&xm,&wm128,&wm64,bar+8*i,rank,m,head,i);
    }
    __syncthreads();
    // This table is recomputed every call. The projection epilogue computes
    // its own angle; no thread reads another cluster's table during this launch.
    float freq=1.f/powf(10000.f,lane*(1.f/32.f));
    for(int i=blockIdx.x*128+tid;i<count*32;i+=gridDim.x*128) {
        int j=i/32,pos=j<tq?tc+j:(j-tq)*4;
        float sn,cs;sincosf(pos*freq,&sn,&cs);rot[i]=make_float2(cs,sn);
    }
    float full[16][4]={},extra[8][4]={};
    #pragma unroll
    for(int p=0;p<8;p++) {
        int slot=p%3,done;
        do {
            asm volatile("{ .reg .pred ok; mbarrier.try_wait.parity.shared::cta.b64 ok,[%1],%2; "
                         "selp.u32 %0,1,0,ok; }":"=r"(done):"r"(bar+8*slot),"r"((p/3)&1):"memory");
        } while(!done);
        if(p<4) stage_product(panels[slot],full);else half_product(panels[slot],extra);
        if(p+3<8) {
            __syncthreads();
            if(!tid) issue_q_stage(panels[slot],&xm,&wm128,&wm64,bar+8*slot,rank,m,head,p+3);
        }
    }
    __syncthreads();
    float *bank=reinterpret_cast<float*>(payload);
    // WGMMA's distributed registers use two adjacent output columns per
    // lane and two rows eight apart. Store so remote reads are contiguous.
    #pragma unroll
    for(int i=0;i<16;i++) {
        int c=i*8+2*(lane%4);
        #pragma unroll
        for(int h=0;h<2;h++) {
            int r=warp*16+lane/4+h*8;
            *reinterpret_cast<float2*>(bank+r*128+c)=make_float2(full[i][2*h],full[i][2*h+1]);
            if(i<8) *reinterpret_cast<float2*>(bank+64*128+r*64+c)=make_float2(extra[i][2*h],extra[i][2*h+1]);
        }
    }
    cluster.sync();
    // Each CTA consumes and writes a disjoint eight-row slice of the tile.
    float *peer[8];
    #pragma unroll
    for(int r=0;r<8;r++) peer[r]=cluster.map_shared_rank(bank,r);
    #pragma unroll
    for(int h=0;h<2;h++) {
        int row=rank*8+h*4+warp;
        float v[4]={};
        #pragma unroll
        for(int p=0;p<8;p++) {
            #pragma unroll
            for(int i=0;i<4;i++) v[i]+=peer[p][row*128+32*i+lane];
        }
        #pragma unroll
        for(int p=0;p<4;p++) {
            #pragma unroll
            for(int i=0;i<4;i++) v[i]+=peer[2*p+i/2][64*128+row*64+(i%2)*32+lane];
        }
        float sq=0.f;
        #pragma unroll
        for(int i=0;i<4;i++) sq=fmaf(v[i],v[i],sq);
        float inv=rsqrtf(warp_sum(sq)/D+1.e-5f);
        #pragma unroll
        for(int i=0;i<4;i++) v[i]=(v[i]*inv)*__bfloat162float(norm[i*32+lane]);
        float sn,cs;sincosf((tc+(m+row)%tq)*freq,&sn,&cs);
        float lo=v[0],hi=v[1];v[0]=fmaf(-hi,sn,lo*cs);v[1]=fmaf(lo,sn,hi*cs);
        #pragma unroll
        for(int i=0;i<4;i++) {
            // On decode's unrotated half, fold the key-side weight before
            // the single BF16 rounding of the query presented to tensor cores.
            if(tq==8 && i>=2) v[i]*=__bfloat162float(knorm[i*32+lane]);
            qt[((size_t)(m+row)*H+head)*D+i*32+lane]=__float2bfloat16_rn(v[i]);
        }
    }
    // No rank may leave while a peer is still reading its shared allocation.
    cluster.sync();
#endif
}
static bool run_clustered(const bf16 *x,const bf16 *w,const bf16 *norm,const bf16 *knorm,bf16 *qt,float2 *rot,
                          int rows,int tq,int tc,int keys,int hidden) {
    if(tq>8 || rows%64 || hidden!=3072 || ((uintptr_t)x%16) || ((uintptr_t)w%16)) return false;
    constexpr size_t shared_size=3*sizeof(Stage64);
    struct Cache {
        alignas(64) CUtensorMap xmap{},wmap{},wsub{};
        const bf16 *xptr=nullptr,*wptr=nullptr;
        int rows=0;bool good=false;
    };
    static thread_local Cache c;
    static bool capable=[](){
        int device=0,cluster=0;
        cudaFuncAttributes attr{};
        return cudaGetDevice(&device)==cudaSuccess &&
               cudaDeviceGetAttribute(&cluster,cudaDevAttrClusterLaunch,device)==cudaSuccess && cluster &&
               cudaFuncGetAttributes(&attr,clustered_query)==cudaSuccess && attr.binaryVersion>=90 && attr.ptxVersion>=90 &&
               cudaFuncSetAttribute(clustered_query,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    3*sizeof(Stage64))==cudaSuccess;
    }();
    if(!capable) return false;
    if(c.xptr!=x || c.wptr!=w || c.rows!=rows) {
        c.good=cluster_map(c.xmap,x,rows,hidden,64) && cluster_map(c.wmap,w,H*D,hidden,128) &&
               cluster_map(c.wsub,w,H*D,hidden,64);
        c.xptr=x;c.wptr=w;c.rows=rows;
    }
    if(!c.good) return false;
    cudaLaunchConfig_t config{};
    config.gridDim=dim3((rows/64)*H*8);config.blockDim=dim3(128);config.dynamicSmemBytes=shared_size;
    cudaLaunchAttribute attribute{};
    attribute.id=cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x=8;attribute.val.clusterDim.y=1;attribute.val.clusterDim.z=1;
    config.attrs=&attribute;config.numAttrs=1;
    cudaError_t rc=cudaLaunchKernelEx(&config,clustered_query,c.xmap,c.wmap,c.wsub,
                                      norm,knorm,qt,rot,tq,tc,tq+keys);
    if(rc!=cudaSuccess) cudaGetLastError();
    return rc==cudaSuccess;
}
#else
static bool run_clustered(const bf16*,const bf16*,const bf16*,const bf16*,bf16*,float2*,int,int,int,int,int) {
    return false;
}
#endif
__device__ __forceinline__ int warp_scan(int n) {
    int lane=threadIdx.x&31;
    #pragma unroll
    for(int step=1;step<32;step*=2) {
        int x=__shfl_up_sync(0xffffffff,n,step);
        if(lane>=step) n+=x;
    }
    return n;
}

// One warp searches all 4096 non-negative BF16 score keys using exact
// bitwise order. Four words per lane represent all candidates. The other
// seven warps help stage the bit planes and expand selected block indices.
__global__ __launch_bounds__(256) void select_planes(const unsigned *tiles,int *output,
                                                      int tc,int stride) {
    int row=blockIdx.x,batch=row/8,query=row%8,p=tc+query;
    int competitive=(p/4)+1-Suffix,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    int *out=output+(size_t)row*Tokens;
    if(competitive<=Keep) {
        for(int i=tid;i<Tokens;i+=256)out[i]=i<=p?i:-1;
        return;
    }
    int blocks=(competitive+63)/64;
    const unsigned *src=tiles+(size_t)batch*(stride/64)*256+query*32;
    __shared__ unsigned bit_table[16][129],chosen[128];
    __shared__ int destination[128];
    // A warp reads a full contiguous tile payload for this query. Padding
    // the transposed table breaks bank conflicts between adjacent bit rows.
    for(int i=tid;i<blocks*32;i+=256){
        int tile=i/32,within=i%32,bit=within/2,word=tile*2+within%2;
        bit_table[bit][word]=src[tile*256+within];
    }
    // Absent whole tiles in a short row carry zero bits; initializing them
    // keeps every lane's full-width warp reduction well defined.
    for(int i=blocks*32+tid;i<64*32;i+=256){
        int tile=i/32,within=i%32;
        bit_table[within/2][tile*2+within%2]=0;
    }
    __syncthreads();
    if(warp==0) {
        unsigned equal[4],greater[4]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            int remaining=competitive-(32*j+lane)*32;
            equal[j]=remaining<=0?0u:(remaining>=32?~0u:((1u<<remaining)-1));
        }
        int need=Keep;
        // All scores are sums of nonnegative terms, with the sign bit zero.
        #pragma unroll
        for(int bit=14;bit>=0;bit--){
            unsigned high[4];
            int local=0;
            #pragma unroll
            for(int j=0;j<4;j++){
                high[j]=equal[j]&bit_table[bit][32*j+lane];
                local+=__popc(high[j]);
            }
            int n=__reduce_add_sync(0xffffffff,local);
            bool keep_high=n>=need;
            #pragma unroll
            for(int j=0;j<4;j++){
                greater[j]|=keep_high?0u:high[j];
                equal[j]=keep_high?high[j]:equal[j]^high[j];
            }
            if(!keep_high)need-=n;
        }
        int prior_eq=0,prior_chosen=0;
        #pragma unroll
        for(int j=0;j<4;j++) {
            unsigned e=equal[j];
            int n=__popc(e),inc=warp_scan(n);
            int take=need-(prior_eq+inc-n);
            if(take<=0)e=0;
            else if(take<n) {
                // At most one word straddles the tie break over all 4096 keys.
                unsigned remain=e;
                for(int i=0;i<take;i++)remain&=remain-1u;
                e^=remain;
            }
            unsigned mask=greater[j]|e;
            int kept=__popc(mask),scan=warp_scan(kept),word=32*j+lane;
            chosen[word]=mask;
            destination[word]=prior_chosen+scan-kept;
            prior_eq+=__shfl_sync(0xffffffff,inc,31);
            prior_chosen+=__shfl_sync(0xffffffff,scan,31);
        }
    }
    __syncthreads();
    unsigned flag=1u<<lane;
    int words=(competitive+31)/32;
    for(int word=warp;word<words;word+=8){
        unsigned mask=chosen[word];
        if(mask&flag){
            int dest=destination[word]+__popc(mask&(flag-1u));
            int id=4*(32*word+lane);
            reinterpret_cast<int4 *>(out)[dest]=make_int4(id,id+1,id+2,id+3);
        }
    }
    if(tid<Suffix*4){int token=competitive*4+tid;out[Keep*4+tid]=token<=p?token:-1;}
}

template<int Items,int Threads=256>
__global__ __launch_bounds__(Threads) void select_blocks(const Key *scores,int *output,int tq,int tc,int stride) {
    constexpr int Warps=Threads/32;
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,row=blockIdx.x,p=tc+row%tq;
    int *out=output+(size_t)row*Tokens;
    int competitive=p/4+1-Suffix;
    if(competitive<=Keep) {
        for(int i=tid;i<Tokens;i+=Threads) out[i]=i<=p?i:-1;
        return;
    }
    const Key *src=scores+(size_t)row*stride;
    int steps=(competitive+Threads-1)/Threads,first=warp*steps*32+lane;
    unsigned vals[Items ? Items : 1];
    if constexpr(Items>0) {
        #pragma unroll
        for(int j=0;j<Items;j++) {
            int col=first+32*j;
            vals[j]=(j<steps && col<competitive)?src[col]:0;
        }
    }
    // A BF16 mantissa has 7 bits. A 512-bin window spans four exponents.
    // Count all keys in that window in one pass; if more keys are needed,
    // jump to the greatest remaining key and continue the exact selection.
    __shared__ int hist[4][512],totals[Warps],eq_total[Warps],prefix,remain,upper,below;
    int hi=0;
    for(int j=0;j<steps;j++) {
        int col=first+j*32;
        unsigned v;
        if constexpr(Items) v=vals[j];
        else v=col<competitive?src[col]:0;
        hi=max(hi,(int)v);
    }
    hi=__reduce_max_sync(0xffffffff,hi);
    if(!lane) totals[warp]=hi;
    __syncthreads();
    if(!tid) {
        upper=0;
        for(int w=0;w<Warps;w++) upper=max(upper,totals[w]);
        remain=Keep;prefix=-1;
    }
    __syncthreads();
    while(prefix<0) {
        int high=upper,lo=max(0,high-511),wanted=remain;
        for(int i=tid;i<2048;i+=Threads) hist[i/512][i%512]=0;
        if(!tid) below=0;
        __syncthreads();
        int submax=0;
        for(int j=0;j<steps;j++) {
            int col=first+j*32;
            unsigned v;
            if constexpr(Items) v=vals[j];
            else v=col<competitive?src[col]:0;
            if(col<competitive && v<=high){
                if(v>=lo) atomicAdd(&hist[warp%4][high-v],1);
                else submax=max(submax,(int)v);
            }
        }
        submax=__reduce_max_sync(0xffffffff,submax);
        if(!lane) atomicMax(&below,submax);
        __syncthreads();
        constexpr int Per=Threads<512?512/Threads:1;
        int count[Per],n=0;
        #pragma unroll
        for(int i=0;i<Per;i++){
            int ix=tid*Per+i;count[i]=ix<512?hist[0][ix]+hist[1][ix]+hist[2][ix]+hist[3][ix]:0;
            n+=count[i];
        }
        int inc=warp_scan(n);
        if(lane==31) totals[warp]=inc;
        __syncthreads();
        int before=inc-n;
        for(int w=0;w<warp;w++) before+=totals[w];
        for(int i=0;i<Per;i++) {
            if(before<wanted && before+count[i]>=wanted){
                prefix=high-(tid*Per+i);remain=wanted-before;
            }
            before+=count[i];
        }
        if(tid==Threads-1 && before<wanted){upper=below;remain=wanted-before;}
        __syncthreads();
    }
    int threshold=prefix,need=remain,greater=0,equal=0;
    #pragma unroll
    for(int j=0;j<(Items?Items:steps);j++) {
        if(j>=steps) continue;
        int col=first+32*j;
        unsigned val;
        if constexpr(Items>0) val=vals[j];
        else val=col<competitive?src[col]:0;
        greater+=__popc(__ballot_sync(0xffffffff,col<competitive && val>threshold));
        equal+=__popc(__ballot_sync(0xffffffff,col<competitive && val==threshold));
    }
    if(!lane){totals[warp]=greater;eq_total[warp]=equal;}
    __syncthreads();
    int eq_before=0,dest=0;
    #pragma unroll
    for(int w=0;w<Warps;w++) {
        if(w<warp){eq_before+=eq_total[w];dest+=totals[w];}
    }
    dest+=min(need,eq_before);
    unsigned left=(1u<<lane)-1u;
    #pragma unroll
    for(int j=0;j<(Items?Items:steps);j++) {
        if(j>=steps) continue;
        int col=first+32*j;
        unsigned val;
        if constexpr(Items>0) val=vals[j];
        else val=col<competitive?src[col]:0;
        unsigned ties=__ballot_sync(0xffffffff,col<competitive && val==threshold);
        bool selected=col<competitive && (val>threshold ||
                         (val==threshold && eq_before+__popc(ties&left)<need));
        unsigned list=__ballot_sync(0xffffffff,selected);
        if(selected) {
            int pos=dest+__popc(list&left);
            reinterpret_cast<int4 *>(out)[pos]=make_int4(4*col,4*col+1,4*col+2,4*col+3);
        }
        dest+=__popc(list);eq_before+=__popc(ties);
    }
    if(tid<4*Suffix){int id=4*competitive+tid;out[4*Keep+tid]=id<=p?id:-1;}
}
}  // namespace isa

extern "C" void solution(const __nv_bfloat16 *hidden_new,const __nv_bfloat16 *cached_ik,
        const __nv_bfloat16 *w_q,const __nv_bfloat16 *w_k,const __nv_bfloat16 *q_norm_w,
        const __nv_bfloat16 *k_norm_w,int *out,int batch,int t_q,int t_c,int hidden,
        int n_heads,int head_dim,int block_size,int topk) {
    using namespace isa;
    if(!batch || !t_q) return;
    int rows=batch*t_q;
    if(t_c+t_q<=Tokens){emit_all<<<rows,256>>>(out,t_q,t_c);return;}
    int keys=(t_c+t_q+3)/4-Suffix;
    int stride=(keys+63)/64*64;
    bool direct=t_q<=8;
    bool split=direct && rows%16==0 && hidden%256==0;
    int parts=split?hidden/256:0;
    size_t nf=(size_t)rows*D,na=(size_t)(t_q+keys)*32;
    size_t nq=(size_t)rows*H*D,nk=direct?0:(size_t)batch*stride*D,ns=(size_t)rows*stride;
    size_t size=nf*4+na*sizeof(float2)+(nq+nk+ns)*2;
    static void *workspace=nullptr;
    static size_t capacity=0;
    if(capacity<size) {
        if(workspace) cudaFree(workspace);
        workspace=nullptr;capacity=0;
        if(cudaMalloc(&workspace,size)!=cudaSuccess) return;
        capacity=size;
    }
    float *new_key=static_cast<float *>(workspace);
    float2 *rot=reinterpret_cast<float2 *>(new_key+nf);
    bf16 *qt=reinterpret_cast<bf16 *>(rot+na);
    bf16 *kt=qt+nq;
    Key *scores=reinterpret_cast<Key *>(kt+nk);
    bool clustered=direct && run_clustered(hidden_new,w_q,q_norm_w,k_norm_w,qt,rot,rows,t_q,t_c,keys,hidden);
    if(!clustered) {
        angles<<<(na+255)/256,256>>>(rot,t_q,t_c,t_q+keys);
        if(split) {
            // Only the fallback allocates device-global split-K partials.
            static float *partial=nullptr;static size_t partial_capacity=0;
            size_t needed=(size_t)parts*rows*H*D;
            if(partial_capacity<needed) {
                if(partial) cudaFree(partial);
                partial=nullptr;partial_capacity=0;
                if(cudaMalloc(&partial,needed*sizeof(float))!=cudaSuccess) return;
                partial_capacity=needed;
            }
            project_split<<<dim3(H*D/64,rows/16,parts),128>>>(hidden_new,w_q,partial,rows,hidden);
            merge_query<<<(rows*H+3)/4,128>>>(partial,q_norm_w,rot,qt,rows,t_q,parts);
        } else tensor_product<true,true><<<dim3(H,(t_q+PM-1)/PM,batch),128>>>(
            hidden_new,w_q,qt,new_key,scores,q_norm_w,rot,t_q,t_c,hidden,keys,stride);
    }
    int new_rows=keys*4>t_c?keys*4-t_c:0;
    if(new_rows)
        tensor_product<true,false><<<dim3(1,(new_rows+PM-1)/PM,batch),128>>>(
            hidden_new,w_k,qt,new_key,scores,k_norm_w,rot,t_q,t_c,hidden,keys,stride);
    if(clustered && t_q==8 && keys<=4096 && rows<=128) {
        factorized_decode<true><<<dim3((keys+63)/64,batch),256>>>(qt,cached_ik,k_norm_w,
                  rot+(size_t)t_q*32,scores,t_c,keys,stride);
        select_planes<<<rows,256>>>(reinterpret_cast<const unsigned *>(scores),out,t_c,stride);
        return;
    }
    if(clustered && t_q==8) {
        factorized_decode<false><<<dim3((keys+63)/64,batch),256>>>(qt,cached_ik,k_norm_w,
                  rot+(size_t)t_q*32,scores,t_c,keys,stride);
    } else if(direct) {
        fused_scores<true><<<dim3((keys+127)/128,1,batch),256>>>(qt,kt,cached_ik,new_key,
                k_norm_w,rot,scores,t_q,t_c,keys,stride);
    } else {
        prepare_keys<<<dim3((keys+3)/4,batch),128>>>(cached_ik,new_key,k_norm_w,rot,kt,
                                                     t_q,t_c,keys,stride);
        tensor_product<false><<<dim3(((keys+127)/128)*((t_q*H+63)/64),1,batch),128>>>(
                qt,kt,qt,new_key,scores,k_norm_w,rot,t_q,t_c,hidden,keys,stride);
    }
    if(keys<=2048) select_blocks<8><<<rows,256>>>(scores,out,t_q,t_c,stride);
    else if(keys<=4096) select_blocks<16><<<rows,256>>>(scores,out,t_q,t_c,stride);
    else if(keys<=8192) select_blocks<32><<<rows,256>>>(scores,out,t_q,t_c,stride);
    else if(keys<=32768) select_blocks<32,1024><<<rows,1024>>>(scores,out,t_q,t_c,stride);
    else select_blocks<0><<<rows,256>>>(scores,out,t_q,t_c,stride);
}
