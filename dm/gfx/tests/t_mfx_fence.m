// MetalFX's public fence contract, with multiple scaler reuses and submissions queued before GPU completion.
// Small constant images keep this about synchronization and lifetime, independent of t_mfx_passes.h's long producer.
#include "../nvn/nvn_mtl.m"
void *front_metal_layer(void) { return NULL; }
module_t *module_of(const void *p) { (void)p; return NULL; }
module_t *g_mod; int g_nmod;
void svc_thread_dump(void) {}
uint64_t now_ns(void) { return bp_now(); }
static int checks, failed;
#define CHECK(c, label) do { checks++; if (!(c)) { failed++; fprintf(stderr, "FAIL: %s\n", label); } } while (0)
@interface FenceWatch : NSObject
@property (nonatomic, weak) id<MTLFence> fence;
@end
@implementation FenceWatch @end

static tex_t texture(uint64_t serial, int w, int h, int format) {
    tex_t t = {.magic = MAGIC('T','E','X',0), .serial = serial, .off = serial << 24};
    t.d = (nvn_texdesc){.target = NVN_TEXTURE_TARGET_2D, .format = format, .width = w, .height = h, .depth = 1, .levels = 1, .samples = 1, .flags = NVN_TEXTURE_FLAGS_IMAGE};
    nvn_tex_layout(&t.d, &t.L); mtl_tex_init(&t); return t;
}
static id<MTLTexture> _Nonnull backing(tex_t *t) {
    id<MTLTexture> tex = tex_mtl(t); if (!tex) abort(); return tex;
}
static void fill(id<MTLTexture> tex) {
    id<MTLCommandBuffer> cb = cl_cb();
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = tex; rp.colorAttachments[0].loadAction = MTLLoadActionClear; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1);
    [[cb renderCommandEncoderWithDescriptor:rp] endEncoding]; [cb commit]; [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "the constant input is initialized");
}
static void pixels(id<MTLTexture> tex) {
    NSUInteger bpp = tex.pixelFormat == MTLPixelFormatRGBA16Float ? 8 : 4;
    id<MTLBuffer> data = [g_dev newBufferWithLength:tex.width * tex.height * bpp options:MTLResourceStorageModeShared];
    if (!data) { CHECK(0, "the output readback buffer allocates"); return; }
    id<MTLCommandBuffer> cb = cl_cb(); id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(tex.width, tex.height, 1)
                 toBuffer:data destinationOffset:0 destinationBytesPerRow:tex.width * bpp destinationBytesPerImage:tex.width * tex.height * bpp];
    [blit endEncoding]; [cb commit]; [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "the scaler output readback completes");
    const __fp16 *p = data.contents; const uint8_t *bytes = data.contents; const float want[4] = {0.25f, 0.5f, 0.75f, 1}; int good = 1;
    for (NSUInteger y = tex.height / 4; y < tex.height * 3 / 4; y++) for (NSUInteger x = tex.width / 4; x < tex.width * 3 / 4; x++)
        for (int c = 0; c < 4; c++) {
            NSUInteger at = 4 * (y * tex.width + x) + c;
            float value = bpp == 8 ? (float)p[at] : bytes[at] / 255.0f;
            good &= fabsf(value - want[c]) < 0.03f;
        }
    CHECK(good, "the scaler and its consumer see the current input pixels");
}
// Observe the actual submission-retirement references without retaining the fences in the test.
static NSArray<FenceWatch *> *watches(void) {
    NSMutableArray<FenceWatch *> *a = [NSMutableArray new];
    pthread_mutex_lock(&g_deferred_mu);
    for (NvDeferredRelease *d in g_deferred) if ([d->object conformsToProtocol:@protocol(MTLFence)]) {
        FenceWatch *w = [FenceWatch new]; w.fence = d->object; [a addObject:w];
    }
    pthread_mutex_unlock(&g_deferred_mu); return a;
}
int main(void) { @autoreleasepool {
    setenv("DM_UPSCALER", "metalfx", 1); setenv("DM_PRESENT_UPSCALE", "metalfx", 1); mtl_init();
    if (![MTLFXSpatialScalerDescriptor supportsMetal4FX:g_dev] || ![MTLFXTemporalScalerDescriptor supportsMetal4FX:g_dev]) {
        puts("SKIP: Metal 4 spatial and temporal MetalFX required"); return 0;
    }
    tex_t col = texture(93001, 64, 64, NVN_FORMAT_RGBA16F), dep = texture(93002, 64, 64, NVN_FORMAT_DEPTH32F),
          mot = texture(93003, 64, 64, NVN_FORMAT_RG16F), temporal = texture(93004, 128, 128, NVN_FORMAT_RGBA16F), spatial = texture(93005, 128, 128, NVN_FORMAT_RGBA16F),
          temporal_copy = texture(93007, 128, 128, NVN_FORMAT_RGBA16F), spatial_copy = texture(93008, 128, 128, NVN_FORMAT_RGBA16F);
    fill(backing(&col));
    p_dlss dlss = {.tex = {&col, &dep, &mot, &temporal}, .net = 93006, .iw = 64, .ih = 64, .ow = 128, .oh = 128, .mv = {1, 1}, .pre_exposure = 1, .reset = 1};
    NvShader *up = [NvShader new]; strcpy(up->key, "0123456789abcdef_b"); up->up_color = UP_COLOR_LINEAR; up->rf.nb = 2;
    up->rf.b[0] = (nvn_rbind){.kind = NVN_RB_TEX, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT, .reg = 0};
    up->rf.b[1] = (nvn_rbind){.kind = NVN_RB_IMG, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT, .reg = 1, .rw = 1};
    mtl_reg_tex(701, &col, NULL); mtl_reg_image(702, &spatial, NULL);
    mtl_sub_begin(); CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull), "the warm-up submission completes"); rec_drain(); defer_drain();
    CHECK(watches().count == 0, "no earlier scaler fence is awaiting retirement");
    id<MTLSharedEvent> hold = [g_dev newSharedEvent];
    if (!hold) abort();
    rec_queue_block(^{ [g_q4 waitForEvent:hold value:1]; });
    uint64_t fence = 0;
    for (int sub = 0; sub < 2; sub++) {
        mtl_sub_begin();
        for (int repeat = 0; repeat < 2; repeat++) {
            NVNcopyRegion region = {0, 0, 0, 128, 128, 1};
            dlss_eval(&dlss);
            CHECK(copy_t2t_draw(backing(&temporal), backing(&temporal_copy), 0, 0, 0, 0, &region, &region, 0, 0), "a GPU consumer follows the temporal scaler");
            S.tex[5][0] = 701; S.img[5][1] = 702;
            const uint32_t rects[8] = {0, 0, 63, 63, 0, 0, 127, 127}; memcpy(S.push[1], rects, sizeof rects);
            CHECK(up_mfx_encode(up), "the spatial scaler encodes through its public fence");
            CHECK(copy_t2t_draw(backing(&spatial), backing(&spatial_copy), 0, 0, 0, 0, &region, &region, 0, 0), "a GPU consumer follows the spatial scaler");
        }
        fence = mtl_sub_commit();
    }
    rec_drain();
    NSArray<FenceWatch *> *pending = watches();
    CHECK(pending.count == 8, "all eight encodes retain their fences while the GPU queue is held");
    for (NSUInteger i = 0; i < pending.count; i++) {
        CHECK(pending[i].fence != nil, "each in-flight fence remains alive after encoding");
        for (NSUInteger j = 0; j < i; j++) CHECK(pending[i].fence != pending[j].fence, "scaler reuses and submissions have distinct fences");
    }
    hold.signaledValue = 1;
    CHECK(mtl_wait(fence, 5000000000ull) && !mtl_last_commit_error(), "both queued submissions and their MetalFX consumers complete");
    pixels(backing(&temporal)); pixels(backing(&spatial));
    pixels(backing(&temporal_copy)); pixels(backing(&spatial_copy));
    defer_drain(); int alive = 0; for (FenceWatch *w in pending) alive += w.fence != nil;
    CHECK(!alive, "completed encodes release every fence without waiting for scaler eviction");
    // Offscreen presents have their own completion handlers, outside the game's submission retirement queue.
    mtl_present_layer(64, 64);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:128 height:128 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> output[2] = {[g_dev newTextureWithDescriptor:td], [g_dev newTextureWithDescriptor:td]};
    id<MTLSharedEvent> present_hold = [g_dev newSharedEvent];
    if (!present_hold) abort();
    [g_q4 waitForEvent:present_hold value:1];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block int kind0 = 0, kind1 = 0;
    for (int i = 0; i < 2; i++) CHECK(present_offscreen_m4(backing(&col), NULL, output[i], ^(int kind) {
        if (i) kind1 = kind; else kind0 = kind; dispatch_semaphore_signal(done);
    }), "an offscreen MetalFX present queues behind the held GPU work");
    present_hold.signaledValue = 1;
    for (int i = 0; i < 2; i++) if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) {
        CHECK(0, "offscreen completion feedback arrives"); return 1;
    }
    CHECK(kind0 == PRESENT_METALFX && kind1 == PRESENT_METALFX, "both offscreen presents and their MetalFX fences complete");
    pixels(output[0]); pixels(output[1]);
    printf("t_mfx_fence: %d checks, %d failed\n", checks, failed); return failed != 0;
}}
