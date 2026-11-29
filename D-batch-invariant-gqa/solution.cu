#include <cuda_bf16.h>
#include <cuda_runtime.h>

using bf16 = __nv_bfloat16;
using u32 = unsigned int;

constexpr int Dim = 128;
constexpr int Group = 6;
constexpr float LogScale = 0.12751743082459868f;
constexpr float Ln2 = 0.6931471805599453f;
constexpr int Split = 64;
constexpr int StatsStride = 132;

__device__ __forceinline__ u32 pack(float a, float b) {
    unsigned int value;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(value) : "f"(a), "f"(b));
    return value;
}

__device__ __forceinline__ u32 pair(const bf16 *p) {
    return *reinterpret_cast<const u32 *>(p);
}

__device__ __forceinline__ void mma(const u32 (&a)[4], u32 b0, u32 b1, float (&s)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1, 4));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2, 4));
}

__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1, 4);
    return x + __shfl_xor_sync(0xffffffff, x, 2, 4);
}

constexpr int QueryTile = 64;
constexpr int Warps = QueryTile / 16;
constexpr int Threads = Warps * 32;
__device__ __forceinline__ void x4_trans(const bf16 *s, u32 (&r)[4]) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void x4(const bf16 *s, u32 (&r)[4]) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void async_copy(bf16 *to,const bf16 *from,bool valid) {
    unsigned a=static_cast<unsigned>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::
                 "r"(a),"l"(from),"r"(valid?16:0));
}
constexpr int Keys = 32;
constexpr int SharedStride = Dim + 8;


constexpr int AttentionKeys=64;
constexpr int Slab=AttentionKeys*Dim;
__device__ __forceinline__ int layout(int row,int col) {
    // 128-byte swizzle, with separate 64-column panels.
    return (col/64)*AttentionKeys*64 + row*64 + ((col%64)^((row&7)*8));
}

__device__ __forceinline__ void copy_panel(bf16 *shared,const bf16 *global,
                                            int start,int length,int hkv) {
    #pragma unroll
    for(int i=threadIdx.x;i<AttentionKeys*(Dim/8);i+=Threads) {
        int row=i/(Dim/8), col=i%(Dim/8)*8, source=start+row;
        int off=(source<length?source:0)*hkv*Dim+col;
        async_copy(shared+layout(row,col),global+off,source<length);
    }
    asm volatile("cp.async.commit_group;");
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ unsigned long long matrix_desc(const void *start,
                    const void *tile,int lbo,int sbo) {
    unsigned addr=(unsigned)__cvta_generic_to_shared(start);
    unsigned base=(unsigned)__cvta_generic_to_shared(tile);
    return ((addr&0x3ffffu)>>4) | ((unsigned long long)lbo<<16) |
           ((unsigned long long)sbo<<32) | ((unsigned long long)((base>>7)&7)<<49) |
           (1ull<<62);
}

__device__ __forceinline__ void wg_qk(const u32 (&a)[8][4],
        const bf16 *tile,float (&c)[8][4]) {
    asm volatile(
        "{\n.reg .pred on,off;\nsetp.eq.u32 on,0,0;\nsetp.ne.u32 off,0,0;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, off, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%37,%38,%39,%40}, %41, on, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%42,%43,%44,%45}, %46, on, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%47,%48,%49,%50}, %51, on, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%52,%53,%54,%55}, %56, on, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%57,%58,%59,%60}, %61, on, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%62,%63,%64,%65}, %66, on, 1, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%67,%68,%69,%70}, %71, on, 1, 1, 0;\n"
        "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}"
        : "=f"(c[0][0]), "=f"(c[0][1]), "=f"(c[0][2]), "=f"(c[0][3]),
          "=f"(c[1][0]), "=f"(c[1][1]), "=f"(c[1][2]), "=f"(c[1][3]),
          "=f"(c[2][0]), "=f"(c[2][1]), "=f"(c[2][2]), "=f"(c[2][3]),
          "=f"(c[3][0]), "=f"(c[3][1]), "=f"(c[3][2]), "=f"(c[3][3]),
          "=f"(c[4][0]), "=f"(c[4][1]), "=f"(c[4][2]), "=f"(c[4][3]),
          "=f"(c[5][0]), "=f"(c[5][1]), "=f"(c[5][2]), "=f"(c[5][3]),
          "=f"(c[6][0]), "=f"(c[6][1]), "=f"(c[6][2]), "=f"(c[6][3]),
          "=f"(c[7][0]), "=f"(c[7][1]), "=f"(c[7][2]), "=f"(c[7][3])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "l"(matrix_desc(tile+0*AttentionKeys*64+0*16,tile,1,64)),
          "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "l"(matrix_desc(tile+0*AttentionKeys*64+1*16,tile,1,64)),
          "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "l"(matrix_desc(tile+0*AttentionKeys*64+2*16,tile,1,64)),
          "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(matrix_desc(tile+0*AttentionKeys*64+3*16,tile,1,64)),
          "r"(a[4][0]), "r"(a[4][1]), "r"(a[4][2]), "r"(a[4][3]), "l"(matrix_desc(tile+1*AttentionKeys*64+0*16,tile,1,64)),
          "r"(a[5][0]), "r"(a[5][1]), "r"(a[5][2]), "r"(a[5][3]), "l"(matrix_desc(tile+1*AttentionKeys*64+1*16,tile,1,64)),
          "r"(a[6][0]), "r"(a[6][1]), "r"(a[6][2]), "r"(a[6][3]), "l"(matrix_desc(tile+1*AttentionKeys*64+2*16,tile,1,64)),
          "r"(a[7][0]), "r"(a[7][1]), "r"(a[7][2]), "r"(a[7][3]), "l"(matrix_desc(tile+1*AttentionKeys*64+3*16,tile,1,64))
        : "memory");
}
__device__ __forceinline__ void wg_pv(const u32 (&a)[4][4],
        const bf16 *tile,float (&c)[16][4]) {
    asm volatile(
        "{\n.reg .pred on,off;\nsetp.eq.u32 on,0,0;\nsetp.ne.u32 off,0,0;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, on, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%69,%70,%71,%72}, %73, on, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%74,%75,%76,%77}, %78, on, 1, 1, 1;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%79,%80,%81,%82}, %83, on, 1, 1, 1;\n"
        "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}"
        : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
          "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
          "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
          "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
          "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
          "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
          "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
          "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]),
          "+f"(c[8][0]), "+f"(c[8][1]), "+f"(c[8][2]), "+f"(c[8][3]),
          "+f"(c[9][0]), "+f"(c[9][1]), "+f"(c[9][2]), "+f"(c[9][3]),
          "+f"(c[10][0]), "+f"(c[10][1]), "+f"(c[10][2]), "+f"(c[10][3]),
          "+f"(c[11][0]), "+f"(c[11][1]), "+f"(c[11][2]), "+f"(c[11][3]),
          "+f"(c[12][0]), "+f"(c[12][1]), "+f"(c[12][2]), "+f"(c[12][3]),
          "+f"(c[13][0]), "+f"(c[13][1]), "+f"(c[13][2]), "+f"(c[13][3]),
          "+f"(c[14][0]), "+f"(c[14][1]), "+f"(c[14][2]), "+f"(c[14][3]),
          "+f"(c[15][0]), "+f"(c[15][1]), "+f"(c[15][2]), "+f"(c[15][3])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "l"(matrix_desc(tile+0*16*64,tile,AttentionKeys*8,64)),
          "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "l"(matrix_desc(tile+1*16*64,tile,AttentionKeys*8,64)),
          "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "l"(matrix_desc(tile+2*16*64,tile,AttentionKeys*8,64)),
          "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(matrix_desc(tile+3*16*64,tile,AttentionKeys*8,64))
        : "memory");
}
#endif


using i8=signed char;
constexpr int Protect=1536;
__device__ __forceinline__ int layout_i8(int row,int col) {
    return row*128+(col^((row&7)*16));
}
__device__ __forceinline__ void mma8(const u32 (&a)[4],u32 b0,u32 b1,int (&v)[4]){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(v[0]),"+r"(v[1]),"+r"(v[2]),"+r"(v[3])
        :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void wg_i128(const u32 (&a)[4][4],
                    i8 *tile,int (&c)[8][4]) {
    asm volatile("{\n.reg .pred on,off;\nsetp.eq.u32 on,0,0;\nsetp.ne.u32 off,0,0;\n"
        "wgmma.fence.sync.aligned;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%36,off;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%37,%38,%39,%40},%41,on;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%42,%43,%44,%45},%46,on;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%47,%48,%49,%50},%51,on;\n"
        "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}"
        : "=r"(c[0][0]), "=r"(c[0][1]), "=r"(c[0][2]), "=r"(c[0][3]),
          "=r"(c[1][0]), "=r"(c[1][1]), "=r"(c[1][2]), "=r"(c[1][3]),
          "=r"(c[2][0]), "=r"(c[2][1]), "=r"(c[2][2]), "=r"(c[2][3]),
          "=r"(c[3][0]), "=r"(c[3][1]), "=r"(c[3][2]), "=r"(c[3][3]),
          "=r"(c[4][0]), "=r"(c[4][1]), "=r"(c[4][2]), "=r"(c[4][3]),
          "=r"(c[5][0]), "=r"(c[5][1]), "=r"(c[5][2]), "=r"(c[5][3]),
          "=r"(c[6][0]), "=r"(c[6][1]), "=r"(c[6][2]), "=r"(c[6][3]),
          "=r"(c[7][0]), "=r"(c[7][1]), "=r"(c[7][2]), "=r"(c[7][3])
        : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "l"(matrix_desc(tile+0*AttentionKeys*128+0*32,tile,1,64)),
          "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "l"(matrix_desc(tile+0*AttentionKeys*128+1*32,tile,1,64)),
          "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "l"(matrix_desc(tile+0*AttentionKeys*128+2*32,tile,1,64)),
          "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(matrix_desc(tile+0*AttentionKeys*128+3*32,tile,1,64))
        : "memory");
}
#endif

struct Packed {
    i8 *q,*k;
    bf16 *v;
    float *qs,*ks;
    int *first_bad;
    int workers;
};
__device__ __forceinline__ void prepare_rows(const bf16 *q,const bf16 *k,const bf16 *v,
        const int *cq,const int *ck,const int *phase,int b,int worker,int hq,int hkv,Packed w) {
    int lo=cq[b],nq=cq[b+1]-lo,ka=ck[b],nk=ck[b+1]-ka;
    if(!nq || (phase[b] && nq==1) || nk<Protect) return;
    __shared__ int earliest[8];
    int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    if(tid<8)earliest[tid]=0x7fffffff;
    __syncthreads();
    int tile_base=(ka+63)/64+b;
    int qr=nq*hq,kround=(nk+63)/64*64;
    for(int index=worker*4+warp;index<qr+kround*hkv;index+=w.workers*4) {
        bool query=index<qr;
        int local=query?index/hq:(index-qr)/hkv;
        int head=query?index%hq:(index-qr)%hkv;
        bool valid=query || local<nk;
        int source=query?(lo+local)*hq+head:((valid?ka+local:ka)*hkv+head);
        const bf16 *src=query?q:k;
        float val[4],norm=0.f,mx=0.f;
        #pragma unroll
        for(int j=0;j<4;j++) {
            int ch=lane+32*j;
            val[j]=valid?__bfloat162float(src[source*Dim+ch]):0.f;
            norm=fmaf(val[j],val[j],norm);mx=fmaxf(mx,fabsf(val[j]));
        }
        for(int k=16;k;k>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,k));
        float inv=mx>0.f?127.f/mx:0.f;
        int packed[4],sq=0;float cross=0.f;
        #pragma unroll
        for(int j=0;j<4;j++) {
            packed[j]=max(-127,min(127,__float2int_rn(val[j]*inv)));
            sq+=packed[j]*packed[j];cross=fmaf(val[j],(float)packed[j],cross);
        }
        for(int k=16;k;k>>=1){
            sq+=__shfl_xor_sync(0xffffffff,sq,k);
            norm+=__shfl_xor_sync(0xffffffff,norm,k);
            cross+=__shfl_xor_sync(0xffffffff,cross,k);
        }
        float scale=sq?sqrtf(norm/(float)sq):0.f;
        // The q/k normalization and quality test are per logical vector.
        bool unsafe=norm>Dim*3.f || (sq && cross*cross < 0.9998f*norm*(float)sq);
        if(query) {
            #pragma unroll
            for(int j=0;j<4;j++) w.q[source*Dim+lane+32*j]=(i8)packed[j];
            if(!lane)w.qs[source]=unsafe?-scale:scale;
        } else {
            int tile=(tile_base+local/64)*hkv+head;
            int row=local%64;
            i8 *ko=w.k+(size_t)tile*Slab;
            bf16 *vo=w.v+(size_t)tile*Slab;
            #pragma unroll
            for(int j=0;j<4;j++) {
                int ch=lane+j*32;
                ko[layout_i8(row,ch)]=(i8)packed[j];
                vo[layout(row,ch)]=valid?v[source*Dim+ch]:__float2bfloat16(0.f);
            }
            if(!lane) {
                w.ks[tile*64+row]=valid?scale:0.f;
                if(valid && unsafe)atomicMin(earliest+head,local);
            }
        }
    }
    __syncthreads();
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.global;":::"memory");
#endif
    if(tid<hkv)w.first_bad[(b*w.workers+worker)*hkv+tid]=earliest[tid];
}

__global__ void prepare_only(const bf16 *q,const bf16 *k,const bf16 *v,const int *cq,
        const int *ck,const int *phase,int hq,int hkv,Packed w) {
    prepare_rows(q,k,v,cq,ck,phase,blockIdx.y,blockIdx.x,hq,hkv,w);
}
__device__ __forceinline__ bool eligible(int vis,int first_bad,float qscale) {
    return vis>=Protect && vis<=first_bad && qscale>=0.f;
}
__device__ __forceinline__ void begin_bulk(void *dst,const void *src,int bytes,
                                           unsigned long long *bar) {
#if __CUDA_ARCH__ >= 900
    if(!threadIdx.x) {
        unsigned ba=(unsigned)__cvta_generic_to_shared(bar);
        unsigned da=(unsigned)__cvta_generic_to_shared(dst);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::
                     "r"(ba),"r"(bytes):"memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::
                     "r"(da),"l"(src),"r"(bytes),"r"(ba):"memory");
    }
#else
    for(int n=threadIdx.x;n<bytes/16;n+=128)
        reinterpret_cast<uint4 *>(dst)[n]=reinterpret_cast<const uint4 *>(src)[n];
#endif
}
__device__ __forceinline__ void finish_bulk(unsigned long long *bar,int parity) {
#if __CUDA_ARCH__ >= 900
    if(!threadIdx.x) {
        unsigned ba=(unsigned)__cvta_generic_to_shared(bar);
        int complete=0;
        while(!complete)
            asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2;"
                         "selp.b32 %0,1,0,p;}":"=r"(complete):"r"(ba),"r"(parity):"memory");
    }
#endif
    __syncthreads();
}
template<bool Quant>
__device__ __noinline__ void prefill(
        const bf16 *__restrict__ q, const bf16 *__restrict__ k, const bf16 *__restrict__ v,
        const int *cq, const int *ck, const int *pos, const int *decode,
        bf16 *__restrict__ out, float *__restrict__ lse, int batch, int hq, int hkv, int tile,int h,Packed w) {
    int b = 0;
    for (int i = 1; i < batch; ++i)
        if (tile >= (cq[i] + QueryTile - 1) / QueryTile + i) b = i;
    const int lo = cq[b], hi = cq[b + 1];
    const int start = lo + (tile - (lo + QueryTile - 1) / QueryTile - b) * QueryTile;
    // A single-query decode uses parallel splits. All prefill chunks use this same kernel.
    if (start >= hi || (decode[b] && hi - lo == 1)) return;
    const int ka = ck[b], len = ck[b + 1] - ka;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row0 = start + warp * 16 + g, row1 = row0 + 8;
    const int value0 = row0 < hi ? min(max(pos[row0], -1), len - 1) + 1 : 0;
    const int value1 = row1 < hi ? min(max(pos[row1], -1), len - 1) + 1 : 0;

    bool active0=row0<hi,active1=row1<hi;
    float qscale[2]={0.f,0.f};
    int first_bad=0x7fffffff;
    if(len>=Protect) {
        for(int i=lane;i<w.workers;i+=32)
            first_bad=min(first_bad,w.first_bad[(b*w.workers+i)*hkv+h/Group]);
        for(int j=16;j;j>>=1)first_bad=min(first_bad,__shfl_xor_sync(0xffffffff,first_bad,j));
        if(active0)qscale[0]=w.qs[row0*hq+h];
        if(active1)qscale[1]=w.qs[row1*hq+h];
    }
    active0=active0 && (Quant==eligible(value0,first_bad,qscale[0]));
    active1=active1 && (Quant==eligible(value1,first_bad,qscale[1]));
    int vis0=active0?value0:0,vis1=active1?value1:0;
    __shared__ __align__(8) unsigned long long kbar,vbar;
    extern __shared__ __align__(1024) bf16 arena[];
    bf16 *sk=arena,*sv=arena+(Quant?Slab/2:Slab);
    __shared__ int warp_limit[Warps],warp_min[Warps],limit,full_limit;
    int local = max(vis0, vis1),full=min(vis0,vis1);
    for (int d=16;d;d>>=1) {
        local=max(local,__shfl_xor_sync(0xffffffff,local,d));
        full=min(full,__shfl_xor_sync(0xffffffff,full,d));
    }
    if (!lane){warp_limit[warp]=local;warp_min[warp]=full;}
    __syncthreads();
    if (tid == 0) {
        int bound=0,entire=0x7fffffff;
        #pragma unroll
        for(int w=0;w<Warps;w++){bound=max(bound,warp_limit[w]);entire=min(entire,warp_min[w]);}
        limit=bound;full_limit=entire;
    }
    __syncthreads();

    u32 qa[Dim / 16][4],q8[Dim/32][4];
    float acc[Dim / 8][4] = {};
    if constexpr(!Quant) {
    #pragma unroll
    for (int j = 0; j < Dim / 16; ++j) {
        int col = j * 16 + 2 * t;
        const bf16 *q0 = q + (row0 * hq + h) * Dim + col;
        const bf16 *q1 = q + (row1 * hq + h) * Dim + col;
        qa[j][0] = row0 < hi ? pair(q0) : 0;
        qa[j][1] = row1 < hi ? pair(q1) : 0;
        qa[j][2] = row0 < hi ? pair(q0 + 8) : 0;
        qa[j][3] = row1 < hi ? pair(q1 + 8) : 0;
    }

    } else {
        #pragma unroll
        for(int j=0;j<Dim/32;j++) {
            int c=j*32+4*t;
            const i8 *p0=w.q+((row0<hi?row0:lo)*hq+h)*Dim+c;
            const i8 *p1=w.q+((row1<hi?row1:lo)*hq+h)*Dim+c;
            q8[j][0]=*reinterpret_cast<const u32 *>(p0);
            q8[j][1]=*reinterpret_cast<const u32 *>(p1);
            q8[j][2]=*reinterpret_cast<const u32 *>(p0+16);
            q8[j][3]=*reinterpret_cast<const u32 *>(p1+16);
        }
    }
    float m[2] = {-__int_as_float(0x7f800000), -__int_as_float(0x7f800000)}, sum[2] = {};
    const bf16 *key0=k+(ka*hkv+h/Group)*Dim;
    const bf16 *val0=v+(ka*hkv+h/Group)*Dim;
    #pragma unroll
    for(int rr=0;rr<2;rr++){
        int row=rr?row1:row0,visible=rr?vis1:vis0;
        if((rr?active1:active0) && visible==0) {
            int hr=row*hq+h;
            if(!t) lse[hr]=-__int_as_float(0x7f800000);
            #pragma unroll
            for(int n=0;n<Dim/8;n++) *reinterpret_cast<u32 *>(out+hr*Dim+n*8+2*t)=0u;
        }
    }
    if(!limit)return;
    int packed0=((ka+63)/64+b)*hkv+h/Group;
    if constexpr(Quant) {
#if __CUDA_ARCH__ >= 900
        if(!tid) {
            unsigned kb=(unsigned)__cvta_generic_to_shared(&kbar);
            unsigned vb=(unsigned)__cvta_generic_to_shared(&vbar);
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; mbarrier.init.shared::cta.b64 [%1],1;"
                         "fence.proxy.async.shared::cta;"::"r"(kb),"r"(vb):"memory");
        }
        __syncthreads();
#endif
        begin_bulk(sk,w.k+(size_t)packed0*Slab,Slab,&kbar);
        begin_bulk(sv,w.v+(size_t)packed0*Slab,Slab*2,&vbar);
    } else {
        copy_panel(sk,key0,0,len,hkv);copy_panel(sv,val0,0,len,hkv);
    }
    for(int base=0;base<limit;base+=AttentionKeys) {
        int id=base/AttentionKeys,packed=packed0+id*hkv;
        float logit[AttentionKeys/8][4]={};
        if constexpr(Quant) {
            finish_bulk(&kbar,id&1);
            i8 *ksm=reinterpret_cast<i8 *>(sk);
            int raw[8][4]={};
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
            asm volatile("fence.proxy.async.shared::cta;":::"memory");
            wg_i128(q8,ksm,raw);
#else
            #pragma unroll
            for(int j=0;j<Dim/32;j++)
                #pragma unroll
                for(int n=0;n<8;n++){
                    const i8 *x=ksm+layout_i8(n*8+g,32*j+4*t);
                    const i8 *y=ksm+layout_i8(n*8+g,32*j+16+4*t);
                    mma8(q8[j],*reinterpret_cast<const u32 *>(x),*reinterpret_cast<const u32 *>(y),raw[n]);
                }
#endif
            finish_bulk(&vbar,id&1);
            if(base+AttentionKeys<limit)
                begin_bulk(sk,w.k+(size_t)(packed+hkv)*Slab,Slab,&kbar);
            #pragma unroll
            for(int n=0;n<8;n++){
                int c=n*8+2*t;
                float k0=w.ks[packed*64+c],k1=w.ks[packed*64+c+1];
                #pragma unroll
                for(int r=0;r<2;r++){
                    logit[n][2*r]=raw[n][2*r]*(qscale[r]*k0);
                    logit[n][2*r+1]=raw[n][2*r+1]*(qscale[r]*k1);
                }
            }
        } else {
            asm volatile("cp.async.wait_group 1;");
            __syncthreads();
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        wg_qk(qa,sk,logit);
#else
        #pragma unroll
        for(int j=0;j<Dim/16;j++)
            #pragma unroll
            for(int n=0;n<AttentionKeys/8;n+=2) {
                u32 frag[4];
                x4(sk+layout(n*8+(lane&7)+(lane>>4)*8,16*j+((lane>>3)&1)*8),frag);
                mma(qa[j],frag[0],frag[1],logit[n]);mma(qa[j],frag[2],frag[3],logit[n+1]);
            }
#endif
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();
            if(base+AttentionKeys<limit) copy_panel(sk,key0,base+AttentionKeys,len,hkv);
        }
        bool all=base+AttentionKeys<=full_limit;
        #pragma unroll
        for(int rr=0;rr<2;rr++) {
            int visible=rr?vis1:vis0;
            float peak=-__int_as_float(0x7f800000);
            if(all) {
                #pragma unroll
                for(int n=0;n<AttentionKeys/8;n++) {
                    float &a=logit[n][2*rr],&c=logit[n][2*rr+1];
                    a*=LogScale;c*=LogScale;peak=fmaxf(peak,fmaxf(a,c));
                }
            } else {
                #pragma unroll
                for(int n=0;n<AttentionKeys/8;n++) {
                    float &a=logit[n][2*rr],&c=logit[n][2*rr+1];
                    int col=base+n*8+2*t;
                    a=col<visible?a*LogScale:-__int_as_float(0x7f800000);
                    c=col+1<visible?c*LogScale:-__int_as_float(0x7f800000);
                    peak=fmaxf(peak,fmaxf(a,c));
                }
            }
            // A power-of-two bucket keeps the running scale unchanged for most tiles.
            // The largest local exp2 is below 2^8. A new bucket rescales exactly once.
            float updated=fmaxf(m[rr],floorf(quad_max(peak)*0.125f)*8.f);
            if(updated>m[rr]) {
                float alpha=exp2f(m[rr]-updated);
                #pragma unroll
                for(int n=0;n<Dim/8;n++){
                    acc[n][2*rr]*=alpha;acc[n][2*rr+1]*=alpha;
                }
                sum[rr]*=alpha;m[rr]=updated;
            }
            float origin=updated==-__int_as_float(0x7f800000)?0.f:updated;
            float added=0.f;
            #pragma unroll
            for(int n=0;n<AttentionKeys/8;n++){
                float &a=logit[n][2*rr],&c=logit[n][2*rr+1];
                a=exp2f(a-origin);c=exp2f(c-origin);
                added+=a;added+=c;
            }
            sum[rr]+=quad_sum(added);
        }
        u32 weights[AttentionKeys/16][4];
        #pragma unroll
        for(int j=0;j<AttentionKeys/16;j++) {
            weights[j][0]=pack(logit[2*j][0],logit[2*j][1]);
            weights[j][1]=pack(logit[2*j][2],logit[2*j][3]);
            weights[j][2]=pack(logit[2*j+1][0],logit[2*j+1][1]);
            weights[j][3]=pack(logit[2*j+1][2],logit[2*j+1][3]);
        }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        wg_pv(weights,sv,acc);
#else
        #pragma unroll
        for(int j=0;j<AttentionKeys/16;j++)
            #pragma unroll
            for(int n=0;n<Dim/8;n+=2){
                u32 frag[4];
                x4_trans(sv+layout(j*16+(lane&15),8*n+8*(lane>>4)),frag);
                mma(weights[j],frag[0],frag[1],acc[n]);mma(weights[j],frag[2],frag[3],acc[n+1]);
            }
#endif
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        int row = rr ? row1 : row0;
        int visible=rr?vis1:vis0;
        if ((rr?active1:active0) && base<visible && visible<=base+AttentionKeys) {
            int headrow = row * hq + h;
            float inv = sum[rr] > 0.0f ? 1.0f / sum[rr] : 0.0f;
            if (!t) lse[headrow] = m[rr] == -__int_as_float(0x7f800000) ?
                    -__int_as_float(0x7f800000) : fmaf(m[rr], Ln2, logf(sum[rr]));
            #pragma unroll
            for (int n = 0; n < Dim / 8; ++n) {
                float a = acc[n][rr * 2] * inv, c = acc[n][rr * 2 + 1] * inv;
                *reinterpret_cast<u32 *>(out + headrow * Dim + n*8 + 2*t) =
                    pack(a == 0.0f ? 0.0f : a, c == 0.0f ? 0.0f : c);
            }
        }
    }
        __syncthreads();
        if(base+AttentionKeys<limit){
            if constexpr(Quant)begin_bulk(sv,w.v+(size_t)(packed+hkv)*Slab,Slab*2,&vbar);
            else copy_panel(sv,val0,base+AttentionKeys,len,hkv);
        }
    }

}


template<bool Quant>
__global__ __launch_bounds__(128) void run_prefill(const bf16 *q,const bf16 *k,const bf16 *v,
        const int *cq,const int *ck,const int *pos,const int *phase,bf16 *o,float *lse,
        int batch,int hq,int hkv,Packed w) {
    prefill<Quant>(q,k,v,cq,ck,pos,phase,o,lse,batch,hq,hkv,blockIdx.y,blockIdx.x,w);
}
__device__ __forceinline__ float warp_sum(float x) {
    for (int n = 16; n; n >>= 1) x += __shfl_down_sync(0xffffffff, x, n);
    return __shfl_sync(0xffffffff, x, 0);
}

union __align__(32) DecodeShared {
    struct { bf16 k[Split][SharedStride], v[Split][SharedStride]; } tile;
    float numerator[4][Group][Dim];
};

struct __align__(32) ShortScratch {
    DecodeShared tile;
    float maxima[4][8],sums[4][8];
};
template<int S> struct __align__(32) LongScratch {
    __align__(32) bf16 panel[S][SharedStride];
    __align__(32) bf16 probabilities[S][8];
    float maxima[4][8],sums[4][8];
};

__device__ __forceinline__ int split_width(int visible) {
    return visible<=1024?64:(visible<=16384?128:256);
}
__device__ __forceinline__ void x2_trans(const bf16 *p,u32 (&r)[2]) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                 :"=r"(r[0]),"=r"(r[1]):"r"(addr));
}
__device__ __noinline__ void short_decode(
        const bf16 *__restrict__ q,const bf16 *__restrict__ k,const bf16 *__restrict__ v,
        const int *cq,const int *ck,const int *pos,const int *phase,float *partials,float2 *stats,
        int hq,int hkv,int splits,ShortScratch &scratch) {
    int b=blockIdx.z,kvh=blockIdx.x,part=blockIdx.y;
    int row=cq[b];
    if(!phase[b] || cq[b+1]-row!=1) return;
    int ka=ck[b],len=ck[b+1]-ka;
    int limit=min(max(pos[row],-1),len-1)+1;
    int base=part*Split;
    if(base>=limit) return;
    int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
    DecodeShared &sm=scratch.tile;
    auto &maxima=scratch.maxima;auto &sums=scratch.sums;
    #pragma unroll
    for(int p=tid;p<Split*(Dim/8);p+=128) {
        int r=p/(Dim/8),c=p%(Dim/8)*8,token=base+r;
        int offset=((ka+(token<limit?token:0))*hkv+kvh)*Dim+c;
        async_copy(&sm.tile.k[r][c],k+offset,token<limit);
        async_copy(&sm.tile.v[r][c],v+offset,token<limit);
    }
    asm volatile("cp.async.commit_group;");
    u32 qr[Dim/16][4];
    #pragma unroll
    for(int j=0;j<Dim/16;j++) {
        const bf16 *p=q+(row*hq+kvh*Group+(g<Group?g:0))*Dim+j*16+2*t;
        qr[j][0]=g<Group?pair(p):0u;
        qr[j][1]=0u;
        qr[j][2]=g<Group?pair(p+8):0u;
        qr[j][3]=0u;
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float s[2][4]={};
    #pragma unroll
    for(int j=0;j<Dim/16;j++) {
        u32 kk[4];
        x4(&sm.tile.k[warp*16+(lane&7)+(lane>>4)*8][j*16+(lane>>3&1)*8],kk);
        mma(qr[j],kk[0],kk[1],s[0]);
        mma(qr[j],kk[2],kk[3],s[1]);
    }
    float largest=-__int_as_float(0x7f800000);
    #pragma unroll
    for(int n=0;n<2;n++)
        #pragma unroll
        for(int i=0;i<2;i++) {
            int token=base+warp*16+n*8+t*2+i;
            s[n][i]=token<limit?s[n][i]*LogScale:-__int_as_float(0x7f800000);
            largest=fmaxf(largest,s[n][i]);
        }
    largest=quad_max(largest);
    if(t==0) maxima[warp][g]=largest;
    __syncthreads();
    largest=fmaxf(fmaxf(maxima[0][g],maxima[1][g]),fmaxf(maxima[2][g],maxima[3][g]));
    float l=0.f;
    #pragma unroll
    for(int n=0;n<2;n++)
        #pragma unroll
        for(int i=0;i<2;i++) {
            s[n][i]=exp2f(s[n][i]-largest);l+=s[n][i];
        }
    l=quad_sum(l);
    if(!t) sums[warp][g]=l;
    u32 p[4]={pack(s[0][0],s[0][1]),0,pack(s[1][0],s[1][1]),0};
    float result[16][2];
    #pragma unroll
    for(int n=0;n<16;n+=2) {
        u32 vv[4];
        x4_trans(&sm.tile.v[16*warp+(lane&15)][8*n+8*(lane>>4)],vv);
        float a[4]={},c[4]={};
        mma(p,vv[0],vv[1],a);mma(p,vv[2],vv[3],c);
        result[n][0]=a[0];result[n][1]=a[1];
        result[n+1][0]=c[0];result[n+1][1]=c[1];
    }
    __syncthreads();
    if(g<Group) {
        #pragma unroll
        for(int n=0;n<16;n++)
            *reinterpret_cast<float2 *>(&sm.numerator[warp][g][n*8+2*t])=
                make_float2(result[n][0],result[n][1]);
    }
    __syncthreads();
    #pragma unroll
    for(int h=0;h<Group;h++) {
        int ix=(b*hq+kvh*Group+h)*splits+part;
        float *dst=partials+ix*Dim;
        dst[tid]=(sm.numerator[0][h][tid]+sm.numerator[1][h][tid])+
                 (sm.numerator[2][h][tid]+sm.numerator[3][h][tid]);
        if(!tid) {
            stats[ix]=make_float2(fmaxf(fmaxf(maxima[0][h],maxima[1][h]),fmaxf(maxima[2][h],maxima[3][h])),
                                  (sums[0][h]+sums[1][h])+(sums[2][h]+sums[3][h]));
        }
    }
}


// KQ^T and V^TP both use the six GQA heads as matrix columns. Each warp owns
// unique output dimensions on the second product, so no vector merge is needed.
__device__ __forceinline__ u32 join_bf16(bf16 lo,bf16 hi) {
    return ((u32)__bfloat16_as_ushort(lo))|((u32)__bfloat16_as_ushort(hi)<<16);
}
template<int S>
__device__ __noinline__ void long_decode(const bf16 *q,const bf16 *k,const bf16 *v,
        int b,int row,int ka,int visible,int hq,int hkv,int parts,float *numerator,
        float2 *statistics,LongScratch<S> &sm) {
    constexpr int Tiles=S/64;
    int kvh=blockIdx.x,part=blockIdx.y,start=part*S;
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
    const bf16 *keys=k+(ka*hkv+kvh)*Dim, *values=v+(ka*hkv+kvh)*Dim;
    #pragma unroll
    for(int j=tid;j<S*Dim/8;j+=128) {
        int r=j/(Dim/8),c=j%(Dim/8)*8;
        int off=((start+r<visible)?start+r:0)*hkv*Dim+c;
        async_copy(&sm.panel[r][c],keys+off,start+r<visible);

    }
    asm volatile("cp.async.commit_group;");
    u32 qb[8][2];
    #pragma unroll
    for(int j=0;j<8;j++) {
        const bf16 *p=q+(row*hq+kvh*Group+(g<Group?g:0))*Dim+j*16+t*2;
        qb[j][0]=g<Group?pair(p):0;qb[j][1]=g<Group?pair(p+8):0;
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float sc[Tiles][4]={};
    #pragma unroll
    for(int j=0;j<8;j++) {
        #pragma unroll
        for(int z=0;z<Tiles;z++) {
            u32 a[4];
            int r=z*64+warp*16+g,c=j*16+2*t;
            a[0]=pair(&sm.panel[r][c]);a[1]=pair(&sm.panel[r+8][c]);
            a[2]=pair(&sm.panel[r][c+8]);a[3]=pair(&sm.panel[r+8][c+8]);
            mma(a,qb[j][0],qb[j][1],sc[z]);
        }
    }
    float peak[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)};
    #pragma unroll
    for(int z=0;z<Tiles;z++) {
        int key=start+z*64+warp*16+g;
        #pragma unroll
        for(int i=0;i<4;i++) {
            int h=i&1;
            sc[z][i]=key+((i>>1)*8)<visible?sc[z][i]*LogScale:-__int_as_float(0x7f800000);
            peak[h]=fmaxf(peak[h],sc[z][i]);
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        for(int d=4;d<=16;d*=2) peak[i]=fmaxf(peak[i],__shfl_xor_sync(0xffffffff,peak[i],d));
        if(!g) sm.maxima[warp][2*t+i]=peak[i];
    }
    __syncthreads();
    #pragma unroll
    for(int j=tid;j<S*Dim/8;j+=128) {
        int r=j/(Dim/8),c=j%(Dim/8)*8;
        int off=((start+r<visible)?start+r:0)*hkv*Dim+c;
        async_copy(&sm.panel[r][c],values+off,start+r<visible);
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for(int i=0;i<2;i++) {
        int h=2*t+i;
        peak[i]=fmaxf(fmaxf(sm.maxima[0][h],sm.maxima[1][h]),fmaxf(sm.maxima[2][h],sm.maxima[3][h]));
    }
    float den[2]={0.f,0.f};
    #pragma unroll
    for(int z=0;z<Tiles;z++) {
        #pragma unroll
        for(int i=0;i<4;i++){
            sc[z][i]=exp2f(sc[z][i]-peak[i&1]);
            den[i&1]+=sc[z][i];
        }
        int r=z*64+warp*16+g;
        *reinterpret_cast<u32 *>(&sm.probabilities[r][2*t])=pack(sc[z][0],sc[z][1]);
        *reinterpret_cast<u32 *>(&sm.probabilities[r+8][2*t])=pack(sc[z][2],sc[z][3]);
    }
    #pragma unroll
    for(int i=0;i<2;i++) {
        for(int d=4;d<=16;d*=2) den[i]+=__shfl_xor_sync(0xffffffff,den[i],d);
        if(!g) sm.sums[warp][2*t+i]=den[i];
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    float acc[2][4]={};
    #pragma unroll
    for(int j=0;j<S/16;j++) {
        u32 prob[2];
        int r=16*j+2*t;
        prob[0]=join_bf16(sm.probabilities[r][g],sm.probabilities[r+1][g]);
        prob[1]=join_bf16(sm.probabilities[r+8][g],sm.probabilities[r+9][g]);
        #pragma unroll
        for(int z=0;z<2;z++) {
            u32 a[4];
            int c=warp*32+z*16+g;
            a[0]=join_bf16(sm.panel[r][c],sm.panel[r+1][c]);
            a[1]=join_bf16(sm.panel[r][c+8],sm.panel[r+1][c+8]);
            a[2]=join_bf16(sm.panel[r+8][c],sm.panel[r+9][c]);
            a[3]=join_bf16(sm.panel[r+8][c+8],sm.panel[r+9][c+8]);
            mma(a,prob[0],prob[1],acc[z]);
        }
    }
    if(t*2<Group) {
        int ix=(b*hq+kvh*Group+2*t)*parts+part;
        float *first=numerator+ix*Dim+warp*32+g;
        float *second=first+parts*Dim;
        #pragma unroll
        for(int z=0;z<2;z++) {
            first[z*16]=acc[z][0];second[z*16]=acc[z][1];
            first[z*16+8]=acc[z][2];second[z*16+8]=acc[z][3];
        }
    }
    if(tid<Group) {
        int ix=(b*hq+kvh*Group+tid)*parts+part;
        statistics[ix]=make_float2(fmaxf(fmaxf(sm.maxima[0][tid],sm.maxima[1][tid]),
                                         fmaxf(sm.maxima[2][tid],sm.maxima[3][tid])),
                                   (sm.sums[0][tid]+sm.sums[1][tid])+
                                   (sm.sums[2][tid]+sm.sums[3][tid]));
    }
}

__global__ __launch_bounds__(128) void short_partition(
        const bf16 *q,const bf16 *k,const bf16 *v,const int *cq,const int *ck,
        const int *pos,const int *phase,float *num,float2 *stats,int hq,int hkv,int parts,Packed w) {
    int b=blockIdx.z;
    if((int)blockIdx.x>=hkv) {
        int worker=blockIdx.y*(gridDim.x-hkv)+blockIdx.x-hkv;
        prepare_rows(q,k,v,cq,ck,phase,b,worker,hq,hkv,w);return;
    }
    if(!phase[b] || cq[b+1]-cq[b]!=1) return;
    int row=cq[b],vis=min(max(pos[row],-1),ck[b+1]-ck[b]-1)+1;
    if(vis>1024 || blockIdx.y*64>=vis) return;
    __shared__ __align__(32) ShortScratch scratch;
    short_decode(q,k,v,cq,ck,pos,phase,num,stats,hq,hkv,parts,scratch);
}
__global__ __launch_bounds__(128) void decode_partition(
        const bf16 *q,const bf16 *k,const bf16 *v,const int *cq,const int *ck,
        const int *pos,const int *phase,float *num,float2 *stats,int hq,int hkv,int parts) {
    int b=blockIdx.z;
    if(!phase[b] || cq[b+1]-cq[b]!=1) return;
    int row=cq[b],ka=ck[b],vis=min(max(pos[row],-1),ck[b+1]-ka-1)+1;
    int width=split_width(vis);
    if(blockIdx.y*width>=vis) return;
    extern __shared__ __align__(128) unsigned char store[];
    if(width==64) return;
    if(width==128) {
        long_decode<128>(q,k,v,b,row,ka,vis,hq,hkv,parts,num,stats,
                         *reinterpret_cast<LongScratch<128> *>(store));
    } else {
        long_decode<256>(q,k,v,b,row,ka,vis,hq,hkv,parts,num,stats,
                         *reinterpret_cast<LongScratch<256> *>(store));
    }
}

__device__ __noinline__ void decode_finish(const int *cq, const int *ck, const int *pos, const int *decode,
        const float *partials,const float2 *stats,bf16 *o,float *lse,int hq,int splits,int b,int head,int axis) {
    if (!decode[b] || cq[b + 1] - cq[b] != 1) return;
    int row = cq[b], tid = threadIdx.x;
    int visible = min(max(pos[row], -1), ck[b+1] - ck[b] - 1) + 1;
    int width=split_width(visible);
    int count=(visible+width-1)/width;
    bool sliced=count>16;
    if(axis && !sliced) return;
    if (!count) {
        if (tid < Dim) o[(row * hq + head) * Dim + tid] = __float2bfloat16(0.0f);
        if (!tid) lse[row * hq + head] = -__int_as_float(0x7f800000);
        return;
    }
    int lane = tid & 31, warp = tid >> 5;
    const float *ptr=partials+(b*hq+head)*splits*Dim;
    const float2 *metadata=stats+(b*hq+head)*splits;
    __shared__ float factor[256],temp[4];
    __shared__ __align__(16) float merged[4][Dim];
    __shared__ float maxval, denom;
    float my_max = -__int_as_float(0x7f800000);
    for (int i = tid; i < count; i += 128)
        my_max = fmaxf(my_max, metadata[i].x);
    for (int n = 16; n; n >>= 1)
        my_max = fmaxf(my_max, __shfl_xor_sync(0xffffffff, my_max, n));
    if (!lane) temp[warp] = my_max;
    __syncthreads();
    if (!tid) {
        float result = temp[0];
        for (int i = 1; i < 4; ++i) result = fmaxf(result, temp[i]);
        maxval = result;
    }
    __syncthreads();
    float my_sum = 0.0f;
    for (int i = tid; i < count; i += 128) {
        float scale = exp2f(metadata[i].x - maxval);
        factor[i] = scale;
        my_sum = fmaf(scale, metadata[i].y, my_sum);
    }
    my_sum = warp_sum(my_sum);
    if (!lane) temp[warp] = my_sum;
    __syncthreads();
    if (!tid) {
        float result = temp[0];
        for (int i = 1; i < 4; ++i) result += temp[i];
        denom = result;
        if(!axis) lse[row*hq+head]=fmaf(maxval,Ln2,logf(result));
    }
    if(sliced) {
        // Four CTAs per head parallelize the merge along the feature dimension.
        float val=0.f; int d=32*axis+lane;
        for(int i=warp;i<count;i+=4) val=fmaf(ptr[i*Dim+d],factor[i],val);
        merged[warp][lane]=val;
        __syncthreads();
        if(!warp) {
            float v=merged[0][lane];
            #pragma unroll
            for(int i=1;i<4;i++) v+=merged[i][lane];
            v/=denom;
            o[(row*hq+head)*Dim+d]=__float2bfloat16(v==0.f?0.f:v);
        }
    } else {
        float4 acc={};
        for(int i=warp;i<count;i+=4) {
            float4 val=*reinterpret_cast<const float4 *>(ptr+i*Dim+lane*4);
            float scale=factor[i];
            acc.x=fmaf(val.x,scale,acc.x);acc.y=fmaf(val.y,scale,acc.y);
            acc.z=fmaf(val.z,scale,acc.z);acc.w=fmaf(val.w,scale,acc.w);
        }
        merged[warp][4*lane]=acc.x;merged[warp][4*lane+1]=acc.y;
        merged[warp][4*lane+2]=acc.z;merged[warp][4*lane+3]=acc.w;
        __syncthreads();
        float val=merged[0][tid];
        #pragma unroll
        for(int i=1;i<4;i++) val+=merged[i][tid];
        val/=denom;
        o[(row*hq+head)*Dim+tid]=__float2bfloat16(val==0.f?0.f:val);
    }
}

__global__ void run_merge(const int *cq,const int *ck,const int *pos,const int *phase,
        const float *n,const float2 *s,bf16 *o,float *lse,int hq,int parts,int axes) {
    int h=blockIdx.x/axes,axis=blockIdx.x%axes;
    decode_finish(cq,ck,pos,phase,n,s,o,lse,hq,parts,blockIdx.y,h,axis);
}
__global__ __launch_bounds__(128) void small_finish(const bf16 *q,const bf16 *k,const bf16 *v,
        const int *cq,const int *ck,const int *pos,const int *phase,bf16 *o,float *lse,
        const float *num,const float2 *meta,int batch,int hq,int hkv,int parts,int axes,Packed w) {
    int b=blockIdx.y,h=blockIdx.x/axes,axis=blockIdx.x%axes;
    if(cq[b+1]==cq[b])return;
    if(phase[b] && cq[b+1]-cq[b]==1) {
        decode_finish(cq,ck,pos,phase,num,meta,o,lse,hq,parts,b,h,axis);
    } else if(!axis) {
        int tile=(cq[b]+63)/64+b;
        prefill<false>(q,k,v,cq,ck,pos,phase,o,lse,batch,hq,hkv,tile,h,w);
        if(ck[b+1]-ck[b]>=Protect)
            prefill<true>(q,k,v,cq,ck,pos,phase,o,lse,batch,hq,hkv,tile,h,w);
    }
}

extern "C" void solution(const bf16 *q,const bf16 *k,const bf16 *v,
        const int *cu_q,const int *cu_k,const int *q_pos,const int *is_decode,
        bf16 *o,float *lse,int batch,int total_q,int total_k,int hq,int hkv,int d) {
    if(!total_q)return;
    int largest=total_k<65536?total_k:65536;
    int parts=(largest+255)/256;
    int mid=((largest<16384?largest:16384)+127)/128;
    int small_parts=((largest<1024?largest:1024)+63)/64;
    if(mid>parts)parts=mid;
    if(small_parts>parts)parts=small_parts;
    if(!parts)parts=1;
    bool maybe_decode=batch>1 || total_q==1,small=total_q<=batch;
    int axes=parts>16?4:1;
    int extra=total_k>=Protect?(small?1:8):0;
    Packed w={};
    if(extra) {
        w.workers=maybe_decode?extra*small_parts:128;
        size_t qr=(size_t)total_q*hq;
        size_t tiles=((total_k+63)/64+batch)*(size_t)hkv;
        size_t packed_rows=tiles*64;
        size_t qbytes=qr*Dim,kbytes=packed_rows*Dim;
        size_t size=qbytes+3*kbytes+(qr+packed_rows)*sizeof(float)+
                    (size_t)batch*w.workers*hkv*sizeof(int);
        static unsigned char *buffer=nullptr;static size_t available=0;
        if(available<size){
            if(buffer)cudaFree(buffer);
            buffer=nullptr;available=0;
            if(cudaMalloc(&buffer,size)!=cudaSuccess)return;
            available=size;
        }
        w.q=reinterpret_cast<i8 *>(buffer);w.k=w.q+qbytes;
        w.v=reinterpret_cast<bf16 *>(w.k+kbytes);
        w.qs=reinterpret_cast<float *>(w.v+kbytes);
        w.ks=w.qs+qr;w.first_bad=reinterpret_cast<int *>(w.ks+packed_rows);
    }
    static float *num=nullptr;static size_t capacity=0;
    float2 *meta=nullptr;
    if(maybe_decode) {
        size_t n=(size_t)batch*hq*parts,bytes=n*(Dim*sizeof(float)+sizeof(float2));
        if(capacity<bytes){
            if(num)cudaFree(num);
            num=nullptr;capacity=0;
            if(cudaMalloc(&num,bytes)!=cudaSuccess)return;
            capacity=bytes;
        }
        meta=reinterpret_cast<float2 *>(num+n*Dim);
        short_partition<<<dim3(hkv+extra,small_parts?small_parts:1,batch),128>>>
            (q,k,v,cu_q,cu_k,q_pos,is_decode,num,meta,hq,hkv,parts,w);
        size_t shared=sizeof(LongScratch<128>);
        if(largest>16384) {
            shared=sizeof(LongScratch<256>);
            static bool configured=false;
            if(!configured){
                if(cudaFuncSetAttribute(decode_partition,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)shared)!=cudaSuccess)return;
                configured=true;
            }
        }
        if(largest>1024)decode_partition<<<dim3(hkv,parts,batch),128,shared>>>(
            q,k,v,cu_q,cu_k,q_pos,is_decode,num,meta,hq,hkv,parts);
    } else if(extra) {
        prepare_only<<<dim3(w.workers,batch),128>>>(q,k,v,cu_q,cu_k,is_decode,hq,hkv,w);
    }
    if(small) {
        small_finish<<<dim3(hq*axes,batch),128,2*Slab*sizeof(bf16)>>>(
            q,k,v,cu_q,cu_k,q_pos,is_decode,o,lse,num,meta,batch,hq,hkv,parts,axes,w);
    } else {
        if(maybe_decode)run_merge<<<dim3(hq*axes,batch),128>>>(
            cu_q,cu_k,q_pos,is_decode,num,meta,o,lse,hq,parts,axes);
        dim3 grid(hq,(total_q+63)/64+batch);
        run_prefill<false><<<grid,128,2*Slab*sizeof(bf16)>>>(
            q,k,v,cu_q,cu_k,q_pos,is_decode,o,lse,batch,hq,hkv,w);
        if(extra)run_prefill<true><<<grid,128,3*Slab>>>(
            q,k,v,cu_q,cu_k,q_pos,is_decode,o,lse,batch,hq,hkv,w);
    }
}
