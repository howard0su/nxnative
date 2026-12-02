#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static id<MTLLibrary> load(id<MTLDevice> d, NSString *p) {
    NSError *error = nil;
    id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:p] error:&error];
    if (!lib) { fprintf(stderr, "%s\n", error.description.UTF8String); exit(1); }
    return lib;
}
static void completed(id<MTLCommandBuffer> cb) {
    [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "%s\n", cb.error.description.UTF8String); exit(1); }
}
int main(int argc, char **argv) { @autoreleasepool {
    if (argc != 3) return 2;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); if (!d) return 77;
    NSString *stem = @(argv[1]); bool masked = atoi(argv[2]) != 0;
    NSDictionary *meta = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:[stem stringByAppendingString:@".res.json"]] options:0 error:nil];
    NSDictionary *rm = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:[stem stringByAppendingString:@".reader.res.json"]] options:0 error:nil];
    unsigned stride = [meta[@"geometry_stride"] unsignedIntValue];
    if (!stride || !rm) return 2;
    id<MTLLibrary> lib = load(d, [stem stringByAppendingString:@".metallib"]);
    id<MTLLibrary> reader = load(d, [stem stringByAppendingString:@".reader.metallib"]);
    id<MTLFunction> fn = [lib newFunctionWithName:@"main0"];
    NSError *error = nil;
    id<MTLComputePipelineState> cs = [d newComputePipelineStateWithFunction:fn error:&error];
    if (!cs) { fprintf(stderr, "%s\n", error.description.UTF8String); return 1; }
    id<MTLBuffer> input = [d newBufferWithLength:3*144*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> output = [d newBufferWithLength:(3*stride+1)*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> indices = [d newBufferWithLength:7*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> info = [d newBufferWithLength:2048 options:MTLResourceStorageModeShared];
    id<MTLBuffer> topology = [d newBufferWithLength:3*4 options:MTLResourceStorageModeShared];
    memset(output.contents, 0xcc, output.length); memset(indices.contents, 0xcc, indices.length);
    float positions[3][4] = {{-1,-1,0,1},{3,-1,0,1},{-1,3,0,1}};
    for (unsigned v=0; v<3; v++) {
        float *p = (float *)input.contents+v*144;
        memcpy(p, positions[v], 16); p[4]=1;
        for (unsigned c=0; c<128; c++) p[16+c] = v*128+c+0.125f;
    }
    uint32_t vi[8] = {3,1,0,0,1,0,0,0}; memcpy(info.contents, vi, sizeof vi);
    uint32_t order[3]={0,1,2}; memcpy(topology.contents, order, sizeof order);
    id<MTLArgumentEncoder> ae = [fn newArgumentEncoderWithBufferIndex:0];
    id<MTLBuffer> args = [d newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
    [ae setArgumentBuffer:args offset:0];
    for (NSDictionary *arg in meta[@"metal"][@"arguments"]) {
        NSString *name = arg[@"msl_name"]; id<MTLBuffer> b = nil;
        if ([name isEqual:@"vertex_output"]) b=input;
        else if ([name isEqual:@"geometry_vb_output"]) b=output;
        else if ([name isEqual:@"geometry_ib_output"]) b=indices;
        else if ([name isEqual:@"vb_info"]) b=info;
        else if ([name isEqual:@"trb_data"]) b=topology;
        if (!b) { fprintf(stderr,"unexpected geometry argument\n"); return 1; }
        [ae setBuffer:b offset:0 atIndex:[arg[@"arg_id"] unsignedIntegerValue]];
    }
    id<MTLCommandQueue> queue = [d newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:cs]; [ce setBuffer:args offset:0 atIndex:0];
    for (id<MTLBuffer> b in @[input,output,indices,info,topology]) [ce useResource:b usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    [ce dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [ce endEncoding]; completed(cb);
    for (unsigned v=0;v<3;v++) {
        if (memcmp((float *)output.contents+v*stride,positions[v],16)) { fprintf(stderr,"position %u differs\n",v);return 1; }
        if (((uint32_t *)indices.contents)[v]!=v) return 1;
    }
    for (unsigned v=3;v<6;v++) if (((uint32_t *)indices.contents)[v]!=UINT32_MAX) return 1;
    if (((uint32_t *)output.contents)[3*stride]!=0xcccccccc || ((uint32_t *)indices.contents)[6]!=0xcccccccc) return 1;
    id<MTLLibrary> pixel = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; fragment float4 pixel(){return float4(1,0,0,1);}" options:nil error:&error];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
    td.usage=MTLTextureUsageRenderTarget;td.storageMode=MTLStorageModeShared;
    id<MTLTexture> target=[d newTextureWithDescriptor:td];
    unsigned masks[]={0,1,2,3,0x80000000u,UINT32_MAX};
    for (NSString *entry in @[@"main0",@"main0_z"]) {
        id<MTLFunction> vf=[reader newFunctionWithName:entry];
        MTLRenderPipelineDescriptor *pd=[MTLRenderPipelineDescriptor new];pd.vertexFunction=vf;pd.fragmentFunction=[pixel newFunctionWithName:@"pixel"];pd.colorAttachments[0].pixelFormat=td.pixelFormat;
        id<MTLRenderPipelineState> ps=[d newRenderPipelineStateWithDescriptor:pd error:&error];
        if(!ps){fprintf(stderr,"%s\n",error.description.UTF8String);return 1;}
        id<MTLArgumentEncoder> ra=[vf newArgumentEncoderWithBufferIndex:0];id<MTLBuffer> rb=[d newBufferWithLength:ra.encodedLength options:MTLResourceStorageModeShared];[ra setArgumentBuffer:rb offset:0];
        for(NSDictionary *arg in rm[@"metal"][@"arguments"]) {
            if(![arg[@"msl_name"] isEqual:@"vb_input"]) return 1;
            [ra setBuffer:output offset:0 atIndex:[arg[@"arg_id"] unsignedIntegerValue]];
        }
        for(unsigned m=0;m<(masked?6u:1u);m++) {
            if(masked)for(unsigned v=0;v<3;v++)((uint32_t *)output.contents)[v*stride+5]=masks[m];
            MTLRenderPassDescriptor *pass=[MTLRenderPassDescriptor new];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
            cb=[queue commandBuffer];id<MTLRenderCommandEncoder> re=[cb renderCommandEncoderWithDescriptor:pass];[re setRenderPipelineState:ps];[re setVertexBuffer:rb offset:0 atIndex:0];[re useResource:output usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[re endEncoding];completed(cb);
            uint8_t rgba[4];[target getBytes:rgba bytesPerRow:4 fromRegion:MTLRegionMake2D(8,8,1,1) mipmapLevel:0];
            bool visible=!masked||(masks[m]&1u);
            if((rgba[0]!=0)!=visible){fprintf(stderr,"%s mask %#x red %u\n",entry.UTF8String,masks[m],rgba[0]);return 1;}
        }
    }
    if ([rm[@"metal"][@"entry_tf"] isKindOfClass:[NSString class]]) {
        id<MTLFunction> feedback = [reader newFunctionWithName:rm[@"metal"][@"entry_tf"]];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = feedback; pd.rasterizationEnabled = NO;
        MTLRenderPassDescriptor *targetless = [MTLRenderPassDescriptor new];
        targetless.renderTargetWidth = targetless.renderTargetHeight = targetless.defaultRasterSampleCount = 1;
        id<MTLRenderPipelineState> ps = [d newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!ps) { fprintf(stderr, "%s\n", error.description.UTF8String); return 1; }
        id<MTLArgumentEncoder> ra = [feedback newArgumentEncoderWithBufferIndex:0];
        id<MTLBuffer> rb = [d newBufferWithLength:ra.encodedLength options:MTLResourceStorageModeShared];
        [ra setArgumentBuffer:rb offset:0];
        for (NSDictionary *arg in rm[@"metal"][@"arguments"])
            [ra setBuffer:output offset:0 atIndex:[arg[@"arg_id"] unsignedIntegerValue]];
        uint32_t remap[] = {2,0,1};
        id<MTLBuffer> orderBuffer = [d newBufferWithBytes:remap length:sizeof remap options:MTLResourceStorageModeShared];
        id<MTLBuffer> captured = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
        memset(captured.contents, 0xcc, captured.length);
        struct { uint32_t offset[4], args[4]; uint64_t order; uint32_t first,count,base_instance,pad; uint64_t reserved; }
            params = {.args={3,1,0,0}, .order=orderBuffer.gpuAddress, .count=3};
        cb = [queue commandBuffer];
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:targetless];
        [re setRenderPipelineState:ps]; [re setVertexBuffer:rb offset:0 atIndex:0];
        [re setVertexBuffer:captured offset:0 atIndex:8]; [re setVertexBytes:&params length:sizeof params atIndex:14];
        [re useResource:output usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        [re useResource:orderBuffer usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
        [re drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:3];
        [re endEncoding]; completed(cb);
        for (unsigned v=0; v<3; v++)
            if (memcmp((uint32_t *)captured.contents+4*v, (uint32_t *)input.contents+144*remap[v]+16, 16)) {
                fprintf(stderr, "geometry feedback did not retain compacted order at vertex %u\n", v); return 1;
            }
        if (((uint32_t *)captured.contents)[12]!=0xcccccccc) return 1;
    }
    puts("Direct geometry compute records, restart indices, reader depth entries and raster visibility passed");
    return 0;
} }
