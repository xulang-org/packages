static BOOL ensure_audio_pipelines(XMDevice *d) {
    if (d.conv1dPipeline && d.convTranspose1dPipeline && d.snakePipeline &&
        d.leakyReluPipeline && d.tanhPipeline && d.adalnPipeline &&
        d.bidirectionalAttnF16Pipeline && d.ropeFreqsPipeline &&
        d.addChannelBiasPipeline) return YES;
    NSString *src =
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "inline float aud_tg_sum(float v, threadgroup float *sh, uint sl, uint sg, uint sc) {\n"
        "    v = simd_sum(v);\n"
        "    if (sl == 0) sh[sg] = v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0) {\n"
        "        float t = (sl < sc) ? sh[sl] : 0.0f;\n"
        "        t = simd_sum(t);\n"
        "        if (sl == 0) sh[0] = t;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return sh[0];\n"
        "}\n"
        "kernel void xu_conv1d_f32(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],\n"
        "    device const float *bias [[buffer(2)]], device float *dst [[buffer(3)]],\n"
        "    constant uint &c_in [[buffer(4)]], constant uint &l_in [[buffer(5)]],\n"
        "    constant uint &c_out [[buffer(6)]], constant uint &l_out [[buffer(7)]],\n"
        "    constant uint &ksize [[buffer(8)]], constant uint &stride [[buffer(9)]],\n"
        "    constant uint &pad [[buffer(10)]], constant uint &dil [[buffer(11)]],\n"
        "    constant uint &groups [[buffer(12)]], constant uint &has_bias [[buffer(13)]],\n"
        "    constant uint &xs [[buffer(14)]], constant uint &ws [[buffer(15)]], constant uint &ds [[buffer(16)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint lo = gid.x, co = gid.y;\n"
        "    if (lo >= l_out || co >= c_out) return;\n"
        "    uint ic_pg = c_in / groups;\n"
        "    uint oc_pg = c_out / groups;\n"
        "    uint g = co / oc_pg;\n"
        "    uint ic_base = g * ic_pg;\n"
        "    float acc = has_bias ? bias[co] : 0.0f;\n"
        "    device const float *wrow = w + co * ws;\n"
        "    int base_t = int(lo * stride) - int(pad);\n"
        "    for (uint ic = 0; ic < ic_pg; ++ic) {\n"
        "        device const float *xrow = x + (ic_base + ic) * xs;\n"
        "        uint woff = ic * ksize;\n"
        "        for (uint k = 0; k < ksize; ++k) {\n"
        "            int ti = base_t + int(k * dil);\n"
        "            if (ti >= 0 && uint(ti) < l_in) {\n"
        "                acc += xrow[uint(ti)] * wrow[woff + k];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    dst[co * ds + lo] = acc;\n"
        "}\n"
        "kernel void xu_conv_transpose1d_f32(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],\n"
        "    device const float *bias [[buffer(2)]], device float *dst [[buffer(3)]],\n"
        "    constant uint &c_in [[buffer(4)]], constant uint &l_in [[buffer(5)]],\n"
        "    constant uint &c_out [[buffer(6)]], constant uint &l_out [[buffer(7)]],\n"
        "    constant uint &ksize [[buffer(8)]], constant uint &stride [[buffer(9)]],\n"
        "    constant uint &pad [[buffer(10)]], constant uint &groups [[buffer(11)]],\n"
        "    constant uint &has_bias [[buffer(12)]],\n"
        "    constant uint &xs [[buffer(13)]], constant uint &ws [[buffer(14)]], constant uint &ds [[buffer(15)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
        "    uint sl = tid2.x, co = tgid.x * 4u + tid2.y, lo = tgid.y;\n"
        "    if (lo >= l_out || co >= c_out) return;\n"
        "    uint ic_pg = c_in / groups;\n"
        "    uint oc_pg = c_out / groups;\n"
        "    uint g = co / oc_pg;\n"
        "    uint oc_local = co - g * oc_pg;\n"
        "    uint ic_base = g * ic_pg;\n"
        "    float acc = 0.0f;\n"
        "    uint w_col_base = oc_local * ksize;\n"
        "    int num0 = int(lo) + int(pad);\n"
        "    int rem = num0 % int(stride);\n"
        "    if (rem < 0) rem += int(stride);\n"
        "    for (uint k = uint(rem); k < ksize; k += stride) {\n"
        "        int num = num0 - int(k);\n"
        "        if (num >= 0) {\n"
        "            uint li = uint(num) / stride;\n"
        "            if (li < l_in) {\n"
        "                for (uint ic = sl; ic < ic_pg; ic += 32u) {\n"
        "                    float xv = x[(ic_base + ic) * xs + li];\n"
        "                    float wv = w[(ic_base + ic) * ws + w_col_base + k];\n"
        "                    acc += xv * wv;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float total = simd_sum(acc);\n"
        "    if (sl == 0u) {\n"
        "        dst[co * ds + lo] = (has_bias ? bias[co] : 0.0f) + total;\n"
        "    }\n"
        "}\n"
        "kernel void xu_add_channel_bias_f32(device float *dst [[buffer(0)]], device const float *bias [[buffer(1)]],\n"
        "    constant uint &rows [[buffer(2)]], constant uint &cols [[buffer(3)]], constant uint &ds [[buffer(4)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x < cols && gid.y < rows) {\n"
        "        dst[gid.y * ds + gid.x] += bias[gid.y];\n"
        "    }\n"
        "}\n"
        "kernel void xu_conv_transpose1d_fold_f32(device const float *u [[buffer(0)]], device const float *bias [[buffer(1)]],\n"
        "    device float *dst [[buffer(2)]], constant uint &li [[buffer(3)]], constant uint &co_n [[buffer(4)]],\n"
        "    constant uint &lo_n [[buffer(5)]], constant uint &ks [[buffer(6)]], constant uint &st [[buffer(7)]],\n"
        "    constant uint &pd [[buffer(8)]], constant uint &hb [[buffer(9)]], constant uint &us [[buffer(10)]],\n"
        "    constant uint &ds [[buffer(11)]], uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint lo = gid.x, co = gid.y;\n"
        "    if (lo < lo_n && co < co_n) {\n"
        "        float acc = hb ? bias[co] : 0.0f;\n"
        "        uint sum = lo + pd;\n"
        "        uint rem = sum % st;\n"
        "        for (uint k = rem; k < ks && k <= sum; k += st) {\n"
        "            uint li_idx = (sum - k) / st;\n"
        "            if (li_idx < li) {\n"
        "                acc += u[(co * ks + k) * us + li_idx];\n"
        "            }\n"
        "        }\n"
        "        dst[co * ds + lo] = acc;\n"
        "    }\n"
        "}\n"
        "kernel void xu_snake_f32(device const float *x [[buffer(0)]], device const float *alpha [[buffer(1)]],\n"
        "    device const float *beta [[buffer(2)]], device float *dst [[buffer(3)]],\n"
        "    constant uint &rows [[buffer(4)]], constant uint &cols [[buffer(5)]],\n"
        "    constant uint &xs [[buffer(6)]], constant uint &ds [[buffer(7)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x < cols && gid.y < rows) {\n"
        "        float v = x[gid.y * xs + gid.x];\n"
        "        float a = alpha[gid.y];\n"
        "        float b = beta[gid.y];\n"
        "        float s = sin(a * v);\n"
        "        dst[gid.y * ds + gid.x] = v + (s * s) / (b + 1e-9f);\n"
        "    }\n"
        "}\n"
        "kernel void xu_leaky_relu_f32(device const float *x [[buffer(0)]], device float *dst [[buffer(1)]],\n"
        "    constant uint &rows [[buffer(2)]], constant uint &cols [[buffer(3)]],\n"
        "    constant uint &xs [[buffer(4)]], constant uint &ds [[buffer(5)]], constant float &slope [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x < cols && gid.y < rows) {\n"
        "        float v = x[gid.y * xs + gid.x];\n"
        "        dst[gid.y * ds + gid.x] = (v >= 0.0f) ? v : (v * slope);\n"
        "    }\n"
        "}\n"
        "kernel void xu_tanh_f32(device const float *x [[buffer(0)]], device float *dst [[buffer(1)]],\n"
        "    constant uint &rows [[buffer(2)]], constant uint &cols [[buffer(3)]],\n"
        "    constant uint &xs [[buffer(4)]], constant uint &ds [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x < cols && gid.y < rows) {\n"
        "        float v = x[gid.y * xs + gid.x];\n"
        "        dst[gid.y * ds + gid.x] = (v > 20.0f) ? 1.0f : ((v < -20.0f) ? -1.0f : tanh(v));\n"
        "    }\n"
        "}\n"
        "kernel void xu_adaln_f32(device const float *x [[buffer(0)]], device const float *scale [[buffer(1)]],\n"
        "    device const float *shift [[buffer(2)]], device float *dst [[buffer(3)]],\n"
        "    constant uint &cols [[buffer(4)]], constant uint &xs [[buffer(5)]],\n"
        "    constant uint &scs [[buffer(6)]], constant uint &shs [[buffer(7)]],\n"
        "    constant uint &ds [[buffer(8)]], constant float &eps [[buffer(9)]],\n"
        "    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg [[threads_per_threadgroup]], uint sl [[thread_index_in_simdgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]], uint sc [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float sh[32];\n"
        "    uint xbase = row * xs, dbase = row * ds;\n"
        "    uint scbase = row * scs, shbase = row * shs;\n"
        "    float lsum = 0.0f, lsq = 0.0f;\n"
        "    for (uint c = tid; c < cols; c += tg) {\n"
        "        float v = x[xbase + c];\n"
        "        lsum += v;\n"
        "        lsq += v * v;\n"
        "    }\n"
        "    float mean = aud_tg_sum(lsum, sh, sl, sg, sc) / float(cols);\n"
        "    float sq_m = aud_tg_sum(lsq, sh, sl, sg, sc) / float(cols);\n"
        "    float var = max(0.0f, sq_m - mean * mean);\n"
        "    float inv = rsqrt(var + eps);\n"
        "    for (uint c = tid; c < cols; c += tg) {\n"
        "        float nrm = (x[xbase + c] - mean) * inv;\n"
        "        dst[dbase + c] = nrm * (1.0f + scale[scbase + c]) + shift[shbase + c];\n"
        "    }\n"
        "}\n"
        "kernel void xu_bidirectional_attn_f16(device const float *q [[buffer(0)]], device const half *k [[buffer(1)]],\n"
        "    device const half *v [[buffer(2)]], device float *dst [[buffer(3)]],\n"
        "    constant uint &seq_len [[buffer(4)]], constant uint &kv_len [[buffer(5)]],\n"
        "    constant uint &n_heads [[buffer(6)]], constant uint &kv_mul [[buffer(7)]],\n"
        "    constant uint &head_dim [[buffer(8)]], constant uint &qs [[buffer(9)]],\n"
        "    constant uint &ks [[buffer(10)]], constant uint &vs [[buffer(11)]],\n"
        "    constant uint &ds [[buffer(12)]], constant float &scale [[buffer(13)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 tg2 [[threads_per_threadgroup]], uint sl [[thread_index_in_simdgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]], uint sct [[simdgroups_per_threadgroup]]) {\n"
        "    threadgroup float sh[32];\n"
        "    uint h = tgid.x, q_row = tgid.y;\n"
        "    uint tid = tid2.x, tg = tg2.x;\n"
        "    if (h >= n_heads || q_row >= seq_len) return;\n"
        "    uint kv_h = h / kv_mul;\n"
        "    uint qbase = q_row * qs + h * head_dim;\n"
        "    uint dbase = q_row * ds + h * head_dim;\n"
        "    float o_reg[8];\n"
        "    for (uint i = 0; i < 8; ++i) { o_reg[i] = 0.0f; }\n"
        "    float rmax = -INFINITY;\n"
        "    float lsum = 0.0f;\n"
        "    for (uint t = 0; t < kv_len; ++t) {\n"
        "        uint kbase = t * ks + kv_h * head_dim;\n"
        "        uint vbase = t * vs + kv_h * head_dim;\n"
        "        float partial = 0.0f;\n"
        "        for (uint d = tid; d < head_dim; d += tg) { partial += q[qbase + d] * float(k[kbase + d]); }\n"
        "        partial = simd_sum(partial);\n"
        "        if (sl == 0) sh[sg] = partial;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0) {\n"
        "            float sv = (sl < sct) ? sh[sl] : 0.0f;\n"
        "            sv = simd_sum(sv);\n"
        "            if (sl == 0) sh[0] = sv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float sc = sh[0] * scale;\n"
        "        float alpha = 0.0f, p = 1.0f;\n"
        "        if (t == 0) { rmax = sc; lsum = 1.0f; }\n"
        "        else { float nm = max(rmax, sc); alpha = exp(rmax - nm); p = exp(sc - nm); lsum = lsum * alpha + p; rmax = nm; }\n"
        "        for (uint d = tid, i = 0; d < head_dim && i < 8; d += tg, ++i) {\n"
        "            o_reg[i] = (t == 0 ? 0.0f : o_reg[i] * alpha) + p * float(v[vbase + d]);\n"
        "        }\n"
        "    }\n"
        "    float inv_sum = 1.0f / lsum;\n"
        "    for (uint d = tid, i = 0; d < head_dim && i < 8; d += tg, ++i) { dst[dbase + d] = o_reg[i] * inv_sum; }\n"
        "}\n"
        "kernel void xu_rope_freqs_f32(device const float *x [[buffer(0)]], device const float *inv_freq [[buffer(1)]],\n"
        "    device float *dst [[buffer(2)]], constant uint &seq_len [[buffer(3)]], constant uint &n_heads [[buffer(4)]],\n"
        "    constant uint &head_dim [[buffer(5)]], constant uint &xs [[buffer(6)]], constant uint &ds [[buffer(7)]],\n"
        "    constant uint &pos_off [[buffer(8)]], constant float &scale [[buffer(9)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint half_d = head_dim >> 1;\n"
        "    uint j = gid.x, h = gid.y, r = gid.z;\n"
        "    if (j < half_d && h < n_heads && r < seq_len) {\n"
        "        float angle = float(pos_off + r) * inv_freq[j];\n"
        "        float c = cos(angle) * scale, s = sin(angle) * scale;\n"
        "        uint xbase = r * xs + h * head_dim;\n"
        "        uint dbase = r * ds + h * head_dim;\n"
        "        float v0 = x[xbase + j];\n"
        "        float v1 = x[xbase + half_d + j];\n"
        "        dst[dbase + j] = v0 * c - v1 * s;\n"
        "        dst[dbase + half_d + j] = v0 * s + v1 * c;\n"
        "    }\n"
        "}\n";
    NSError *error = nil;
    id<MTLLibrary> lib = [d.gpu newLibraryWithSource:src options:nil error:&error];
    if (!lib) return NO;
    id<MTLComputePipelineState> p0 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_conv1d_f32"] error:&error];
    id<MTLComputePipelineState> p1 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_conv_transpose1d_f32"] error:&error];
    id<MTLComputePipelineState> p2 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_snake_f32"] error:&error];
    id<MTLComputePipelineState> p3 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_leaky_relu_f32"] error:&error];
    id<MTLComputePipelineState> p4 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_tanh_f32"] error:&error];
    id<MTLComputePipelineState> p5 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_adaln_f32"] error:&error];
    id<MTLComputePipelineState> p6 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_bidirectional_attn_f16"] error:&error];
    id<MTLComputePipelineState> p7 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_rope_freqs_f32"] error:&error];
    id<MTLComputePipelineState> p8 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_add_channel_bias_f32"] error:&error];
    id<MTLComputePipelineState> p9 = [d.gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"xu_conv_transpose1d_fold_f32"] error:&error];
    if (!p0 || !p1 || !p2 || !p3 || !p4 || !p5 || !p6 || !p7 || !p8 || !p9) return NO;
    d.conv1dPipeline = p0;
    d.convTranspose1dPipeline = p1;
    d.snakePipeline = p2;
    d.leakyReluPipeline = p3;
    d.tanhPipeline = p4;
    d.adalnPipeline = p5;
    d.bidirectionalAttnF16Pipeline = p6;
    d.ropeFreqsPipeline = p7;
    d.addChannelBiasPipeline = p8;
    d.convTransposeFoldPipeline = p9;
    return YES;
}

static xu_int conv1d_f32_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int biash,
                              const xu_i64_span *params) { @autoreleasepool {
    if (!params || !host_range(params->len, params->data, 0, params->len) || params->len < 5) return XM_BOUNDS;
    const xu_int *pv = params->data;
    xu_int ksize = pv[0], stride = pv[1], pad = pv[2], dil = pv[3], groups = pv[4];
    xu_int pad_right = (params->len >= 6) ? pv[5] : pad;
    if (ksize <= 0 || stride <= 0 || pad < 0 || pad_right < 0 || dil <= 0 || groups <= 0) return XM_SHAPE;
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *x = lookup(xh, MATRIX_F32), *w = lookup(wh, MATRIX_F32);
    if (!c || !x || !w) RETURN(XM_HANDLE);
    XMMatrix *b = (biash > 0) ? lookup(biash, MATRIX_F32) : nil;
    if (biash > 0 && !b) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) {
        xu_int berr = 0;
        batch = lookup_batch_for(bh, c, &berr);
        if (!batch) RETURN(berr);
    }
    if (x.owner != c.owner || w.owner != c.owner || (b && b.owner != c.owner)) RETURN(XM_DEVICE);
    NSUInteger c_in = x.rows, l_in = x.columns, c_out = c.rows;
    if (c_in == 0 || l_in == 0 || c_out == 0 || (c_in % (NSUInteger)groups) != 0 || (c_out % (NSUInteger)groups) != 0) RETURN(XM_SHAPE);
    xu_int eff_k = dil * (ksize - 1) + 1;
    xu_int num = (xu_int)l_in + pad + pad_right - eff_k;
    if (num < 0) RETURN(XM_SHAPE);
    NSUInteger l_out = (NSUInteger)(num / stride + 1);
    NSUInteger ic_pg = c_in / (NSUInteger)groups;
    if (c.columns != l_out || w.rows != c_out || w.columns != ic_pg * (NSUInteger)ksize) RETURN(XM_SHAPE);
    if (b && (b.rows != 1 || b.columns != c_out)) RETURN(XM_SHAPE);
    if (c == x || c == w || (b && c == b)) RETURN(XM_ALIAS);
    NSMutableArray<XMBuffer *> *inputs = [NSMutableArray arrayWithObjects:x, w, nil];
    if (b) [inputs addObject:b];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || x.poisoned || w.poisoned || (b && b.poisoned)) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, x) || !batch_normal_input(batch, w) || (b && !batch_normal_input(batch, b))) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    if (ksize == 1 && stride == 1 && pad == 0 && pad_right == 0 && groups == 1) {
        MPSMatrixMultiplication *mm = matrix_kernel_ex(d, c, w, NO, NO);
        if (!mm) RETURN(XM_ALLOC);
        id retainOp = mm;
        @try {
            [mm encodeToCommandBuffer:command leftMatrix:w.matrix rightMatrix:x.matrix resultMatrix:c.matrix];
            if (b) {
                id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
                if (!enc) RETURN(XM_COMMAND);
                uint32_t co = (uint32_t)c_out, lo = (uint32_t)l_out, ds = (uint32_t)(c.rowBytes / 4);
                NSUInteger maxT = d.addChannelBiasPipeline.maxTotalThreadsPerThreadgroup;
                NSUInteger tx = MIN((NSUInteger)32, maxT);
                NSUInteger ty = MIN((NSUInteger)8, maxT / MAX((NSUInteger)1, tx));
                [enc setComputePipelineState:d.addChannelBiasPipeline];
                [enc setBuffer:c.memory offset:0 atIndex:0];
                [enc setBuffer:b.memory offset:0 atIndex:1];
                [enc setBytes:&co length:sizeof(co) atIndex:2];
                [enc setBytes:&lo length:sizeof(lo) atIndex:3];
                [enc setBytes:&ds length:sizeof(ds) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((l_out + tx - 1) / tx, (c_out + ty - 1) / ty, 1)
                    threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
                [enc endEncoding];
                retainOp = d.addChannelBiasPipeline;
            }
        } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
        xu_int handle = finish_op(batch, d, c, inputs, command, retainOp);
        if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
        RETURN(handle);
    }
    @try {
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) RETURN(XM_COMMAND);
        uint32_t ci = (uint32_t)c_in, li = (uint32_t)l_in, co = (uint32_t)c_out, lo = (uint32_t)l_out;
        uint32_t ks = (uint32_t)ksize, st = (uint32_t)stride, pd = (uint32_t)pad, dl = (uint32_t)dil, gp = (uint32_t)groups;
        uint32_t hb = b ? 1u : 0u;
        uint32_t xs = (uint32_t)(x.rowBytes / 4), ws = (uint32_t)(w.rowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
        NSUInteger maxT = d.conv1dPipeline.maxTotalThreadsPerThreadgroup;
        NSUInteger tx = MIN((NSUInteger)16, maxT);
        NSUInteger ty = MIN((NSUInteger)16, maxT / MAX((NSUInteger)1, tx));
        [enc setComputePipelineState:d.conv1dPipeline];
        [enc setBuffer:x.memory offset:0 atIndex:0];
        [enc setBuffer:w.memory offset:0 atIndex:1];
        [enc setBuffer:(b ? b.memory : x.memory) offset:0 atIndex:2];
        [enc setBuffer:c.memory offset:0 atIndex:3];
        [enc setBytes:&ci length:sizeof(ci) atIndex:4];
        [enc setBytes:&li length:sizeof(li) atIndex:5];
        [enc setBytes:&co length:sizeof(co) atIndex:6];
        [enc setBytes:&lo length:sizeof(lo) atIndex:7];
        [enc setBytes:&ks length:sizeof(ks) atIndex:8];
        [enc setBytes:&st length:sizeof(st) atIndex:9];
        [enc setBytes:&pd length:sizeof(pd) atIndex:10];
        [enc setBytes:&dl length:sizeof(dl) atIndex:11];
        [enc setBytes:&gp length:sizeof(gp) atIndex:12];
        [enc setBytes:&hb length:sizeof(hb) atIndex:13];
        [enc setBytes:&xs length:sizeof(xs) atIndex:14];
        [enc setBytes:&ws length:sizeof(ws) atIndex:15];
        [enc setBytes:&ds length:sizeof(ds) atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake((l_out + tx - 1) / tx, (c_out + ty - 1) / ty, 1)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
        [enc endEncoding];
    } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    xu_int handle = finish_op(batch, d, c, inputs, command, d.conv1dPipeline);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(conv1d_f32)(xu_int dst, xu_int x, xu_int weight, xu_int bias, const xu_i64_span *params) {
    return conv1d_f32_impl(-1, dst, x, weight, bias, params);
}
xu_int XM_API(batch_conv1d_f32)(xu_int batch, xu_int dst, xu_int x, xu_int weight, xu_int bias, const xu_i64_span *params) {
    return conv1d_f32_impl(batch < 0 ? 0 : batch, dst, x, weight, bias, params);
}

static xu_int conv_transpose1d_f32_impl(xu_int bh, xu_int dst, xu_int xh, xu_int wh, xu_int biash,
                                        const xu_i64_span *params) { @autoreleasepool {
    if (!params || !host_range(params->len, params->data, 0, params->len) || params->len < 5) return XM_BOUNDS;
    const xu_int *pv = params->data;
    xu_int ksize = pv[0], stride = pv[1], pad = pv[2], out_pad = pv[3], groups = pv[4];
    xu_int crop_right = (params->len >= 6) ? pv[5] : 0;
    if (ksize <= 0 || stride <= 0 || pad < 0 || out_pad < 0 || out_pad >= stride || groups <= 0 || crop_right < 0) return XM_SHAPE;
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *x = lookup(xh, MATRIX_F32), *w = lookup(wh, MATRIX_F32);
    if (!c || !x || !w) RETURN(XM_HANDLE);
    XMMatrix *b = (biash > 0) ? lookup(biash, MATRIX_F32) : nil;
    if (biash > 0 && !b) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) {
        xu_int berr = 0;
        batch = lookup_batch_for(bh, c, &berr);
        if (!batch) RETURN(berr);
    }
    if (x.owner != c.owner || w.owner != c.owner || (b && b.owner != c.owner)) RETURN(XM_DEVICE);
    NSUInteger c_in = x.rows, l_in = x.columns, c_out = c.rows;
    if (c_in == 0 || l_in == 0 || c_out == 0 || (c_in % (NSUInteger)groups) != 0 || (c_out % (NSUInteger)groups) != 0) RETURN(XM_SHAPE);
    xu_int l_out_s = ((xu_int)l_in - 1) * stride - 2 * pad + ksize + out_pad - crop_right;
    if (l_out_s <= 0) RETURN(XM_SHAPE);
    NSUInteger l_out = (NSUInteger)l_out_s;
    NSUInteger oc_pg = c_out / (NSUInteger)groups;
    if (c.columns != l_out || w.rows != c_in || w.columns != oc_pg * (NSUInteger)ksize) RETURN(XM_SHAPE);
    if (b && (b.rows != 1 || b.columns != c_out)) RETURN(XM_SHAPE);
    if (c == x || c == w || (b && c == b)) RETURN(XM_ALIAS);
    NSMutableArray<XMBuffer *> *inputs = [NSMutableArray arrayWithObjects:x, w, nil];
    if (b) [inputs addObject:b];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || x.poisoned || w.poisoned || (b && b.poisoned)) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, x) || !batch_normal_input(batch, w) || (b && !batch_normal_input(batch, b))) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    id opKeep = d.convTranspose1dPipeline;
    NSUInteger uRows = c_out * (NSUInteger)ksize;
    BOOL useMps = (groups == 1 && uRows > 0 && uRows <= MATRIX_MAX_DIM && l_in <= MATRIX_MAX_DIM);
    if (useMps) {
        NSUInteger uRowBytes = [MPSMatrixDescriptor rowBytesFromColumns:MAX((NSUInteger)1, l_in)
            dataType:MPSDataTypeFloat32];
        if (!uRowBytes || uRowBytes < l_in * 4 || uRowBytes > SIZE_MAX / uRows) {
            useMps = NO;
        } else {
            NSUInteger uBytes = MAX((NSUInteger)16, uRows * uRowBytes);
            if (uBytes > d.gpu.maxBufferLength) {
                useMps = NO;
            } else {
                @try {
                    id<MTLBuffer> uBuf = [d.gpu newBufferWithLength:uBytes options:MTLResourceStorageModePrivate];
                    MPSMatrixDescriptor *uDesc = uBuf ? [MPSMatrixDescriptor matrixDescriptorWithRows:uRows
                        columns:l_in rowBytes:uRowBytes dataType:MPSDataTypeFloat32] : nil;
                    MPSMatrix *uMat = uDesc ? [[MPSMatrix alloc] initWithBuffer:uBuf descriptor:uDesc] : nil;
                    MPSMatrixMultiplication *mm = uMat ? [[MPSMatrixMultiplication alloc] initWithDevice:d.gpu
                        transposeLeft:YES transposeRight:NO resultRows:uRows resultColumns:l_in
                        interiorColumns:c_in alpha:1.0 beta:0.0] : nil;
                    if (!uBuf || !uDesc || !uMat || !mm) RETURN(XM_ALLOC);
                    [mm encodeToCommandBuffer:command leftMatrix:w.matrix rightMatrix:x.matrix resultMatrix:uMat];
                    id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
                    if (!enc) RETURN(XM_COMMAND);
                    uint32_t li = (uint32_t)l_in, co = (uint32_t)c_out, lo = (uint32_t)l_out;
                    uint32_t ks = (uint32_t)ksize, st = (uint32_t)stride, pd = (uint32_t)pad;
                    uint32_t hb = b ? 1u : 0u;
                    uint32_t us = (uint32_t)(uRowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
                    NSUInteger maxT = d.convTransposeFoldPipeline.maxTotalThreadsPerThreadgroup;
                    NSUInteger tx = 32;
                    NSUInteger ty = MIN((NSUInteger)4, maxT / 32);
                    if (ty < 1) ty = 1;
                    [enc setComputePipelineState:d.convTransposeFoldPipeline];
                    [enc setBuffer:uBuf offset:0 atIndex:0];
                    [enc setBuffer:(b ? b.memory : c.memory) offset:0 atIndex:1];
                    [enc setBuffer:c.memory offset:0 atIndex:2];
                    [enc setBytes:&li length:sizeof(li) atIndex:3];
                    [enc setBytes:&co length:sizeof(co) atIndex:4];
                    [enc setBytes:&lo length:sizeof(lo) atIndex:5];
                    [enc setBytes:&ks length:sizeof(ks) atIndex:6];
                    [enc setBytes:&st length:sizeof(st) atIndex:7];
                    [enc setBytes:&pd length:sizeof(pd) atIndex:8];
                    [enc setBytes:&hb length:sizeof(hb) atIndex:9];
                    [enc setBytes:&us length:sizeof(us) atIndex:10];
                    [enc setBytes:&ds length:sizeof(ds) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake((l_out + tx - 1) / tx, (c_out + ty - 1) / ty, 1)
                        threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
                    [enc endEncoding];
                    opKeep = @[mm, uMat, uBuf, d.convTransposeFoldPipeline];
                } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
            }
        }
    }
    if (!useMps) {
        @try {
            id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
            if (!enc) RETURN(XM_COMMAND);
            uint32_t ci = (uint32_t)c_in, li = (uint32_t)l_in, co = (uint32_t)c_out, lo = (uint32_t)l_out;
            uint32_t ks = (uint32_t)ksize, st = (uint32_t)stride, pd = (uint32_t)pad, gp = (uint32_t)groups;
            uint32_t hb = b ? 1u : 0u;
            uint32_t xs = (uint32_t)(x.rowBytes / 4), ws = (uint32_t)(w.rowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
            NSUInteger maxT = d.convTranspose1dPipeline.maxTotalThreadsPerThreadgroup;
            NSUInteger tx = 32;
            NSUInteger ty = MIN((NSUInteger)4, maxT / 32);
            if (ty < 1) ty = 1;
            [enc setComputePipelineState:d.convTranspose1dPipeline];
            [enc setBuffer:x.memory offset:0 atIndex:0];
            [enc setBuffer:w.memory offset:0 atIndex:1];
            [enc setBuffer:(b ? b.memory : x.memory) offset:0 atIndex:2];
            [enc setBuffer:c.memory offset:0 atIndex:3];
            [enc setBytes:&ci length:sizeof(ci) atIndex:4];
            [enc setBytes:&li length:sizeof(li) atIndex:5];
            [enc setBytes:&co length:sizeof(co) atIndex:6];
            [enc setBytes:&lo length:sizeof(lo) atIndex:7];
            [enc setBytes:&ks length:sizeof(ks) atIndex:8];
            [enc setBytes:&st length:sizeof(st) atIndex:9];
            [enc setBytes:&pd length:sizeof(pd) atIndex:10];
            [enc setBytes:&gp length:sizeof(gp) atIndex:11];
            [enc setBytes:&hb length:sizeof(hb) atIndex:12];
            [enc setBytes:&xs length:sizeof(xs) atIndex:13];
            [enc setBytes:&ws length:sizeof(ws) atIndex:14];
            [enc setBytes:&ds length:sizeof(ds) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake((c_out + ty - 1) / ty, l_out, 1)
                threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
            [enc endEncoding];
        } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    }
    xu_int handle = finish_op(batch, d, c, inputs, command, opKeep);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(conv_transpose1d_f32)(xu_int dst, xu_int x, xu_int weight, xu_int bias, const xu_i64_span *params) {
    return conv_transpose1d_f32_impl(-1, dst, x, weight, bias, params);
}
xu_int XM_API(batch_conv_transpose1d_f32)(xu_int batch, xu_int dst, xu_int x, xu_int weight, xu_int bias, const xu_i64_span *params) {
    return conv_transpose1d_f32_impl(batch < 0 ? 0 : batch, dst, x, weight, bias, params);
}

static xu_int snake_f32_impl(xu_int bh, xu_int dst, xu_int xh, xu_int ah, xu_int bth) { @autoreleasepool {
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *x = lookup(xh, MATRIX_F32), *a = lookup(ah, MATRIX_F32);
    if (!c || !x || !a) RETURN(XM_HANDLE);
    XMMatrix *bt = (bth > 0) ? lookup(bth, MATRIX_F32) : nil;
    if (bth > 0 && !bt) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) {
        xu_int berr = 0;
        batch = lookup_batch_for(bh, c, &berr);
        if (!batch) RETURN(berr);
    }
    if (x.owner != c.owner || a.owner != c.owner || (bt && bt.owner != c.owner)) RETURN(XM_DEVICE);
    if (c.rows != x.rows || c.columns != x.columns ||
        a.rows != 1 || a.columns != c.rows ||
        (bt && (bt.rows != 1 || bt.columns != c.rows))) RETURN(XM_SHAPE);
    if (c == x || c == a || (bt && c == bt)) RETURN(XM_ALIAS);
    NSMutableArray<XMBuffer *> *inputs = [NSMutableArray arrayWithObjects:x, a, nil];
    if (bt && bt != a) [inputs addObject:bt];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || x.poisoned || a.poisoned || (bt && bt.poisoned)) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, x) || !batch_normal_input(batch, a) || (bt && !batch_normal_input(batch, bt))) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    @try {
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) RETURN(XM_COMMAND);
        uint32_t rows = (uint32_t)c.rows, cols = (uint32_t)c.columns;
        uint32_t xs = (uint32_t)(x.rowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
        NSUInteger maxT = d.snakePipeline.maxTotalThreadsPerThreadgroup;
        NSUInteger tx = MIN((NSUInteger)16, maxT);
        NSUInteger ty = MIN((NSUInteger)16, maxT / MAX((NSUInteger)1, tx));
        [enc setComputePipelineState:d.snakePipeline];
        [enc setBuffer:x.memory offset:0 atIndex:0];
        [enc setBuffer:a.memory offset:0 atIndex:1];
        [enc setBuffer:(bt ? bt.memory : a.memory) offset:0 atIndex:2];
        [enc setBuffer:c.memory offset:0 atIndex:3];
        [enc setBytes:&rows length:sizeof(rows) atIndex:4];
        [enc setBytes:&cols length:sizeof(cols) atIndex:5];
        [enc setBytes:&xs length:sizeof(xs) atIndex:6];
        [enc setBytes:&ds length:sizeof(ds) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((cols + tx - 1) / tx, (rows + ty - 1) / ty, 1)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
        [enc endEncoding];
    } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    xu_int handle = finish_op(batch, d, c, inputs, command, d.snakePipeline);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(snake_f32)(xu_int dst, xu_int x, xu_int alpha, xu_int beta) {
    return snake_f32_impl(-1, dst, x, alpha, beta);
}
xu_int XM_API(batch_snake_f32)(xu_int batch, xu_int dst, xu_int x, xu_int alpha, xu_int beta) {
    return snake_f32_impl(batch < 0 ? 0 : batch, dst, x, alpha, beta);
}

static xu_int leaky_relu_f32_impl(xu_int bh, xu_int dst, xu_int xh, xu_int slope_bits) { @autoreleasepool {
    if (slope_bits < 0 || (xu_uint)slope_bits > UINT32_MAX) return XM_NUMERICS;
    uint32_t sb = (uint32_t)slope_bits;
    float slope = 0.0f;
    memcpy(&slope, &sb, 4);
    if (!isfinite(slope)) return XM_NUMERICS;
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *x = lookup(xh, MATRIX_F32);
    if (!c || !x) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) {
        xu_int berr = 0;
        batch = lookup_batch_for(bh, c, &berr);
        if (!batch) RETURN(berr);
    }
    if (x.owner != c.owner) RETURN(XM_DEVICE);
    if (c.rows != x.rows || c.columns != x.columns) RETURN(XM_SHAPE);
    if (c == x) RETURN(XM_ALIAS);
    NSArray<XMBuffer *> *inputs = @[x];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || x.poisoned) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, x)) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    @try {
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) RETURN(XM_COMMAND);
        uint32_t rows = (uint32_t)c.rows, cols = (uint32_t)c.columns;
        uint32_t xs = (uint32_t)(x.rowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
        NSUInteger maxT = d.leakyReluPipeline.maxTotalThreadsPerThreadgroup;
        NSUInteger tx = MIN((NSUInteger)16, maxT);
        NSUInteger ty = MIN((NSUInteger)16, maxT / MAX((NSUInteger)1, tx));
        [enc setComputePipelineState:d.leakyReluPipeline];
        [enc setBuffer:x.memory offset:0 atIndex:0];
        [enc setBuffer:c.memory offset:0 atIndex:1];
        [enc setBytes:&rows length:sizeof(rows) atIndex:2];
        [enc setBytes:&cols length:sizeof(cols) atIndex:3];
        [enc setBytes:&xs length:sizeof(xs) atIndex:4];
        [enc setBytes:&ds length:sizeof(ds) atIndex:5];
        [enc setBytes:&slope length:sizeof(slope) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((cols + tx - 1) / tx, (rows + ty - 1) / ty, 1)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
        [enc endEncoding];
    } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    xu_int handle = finish_op(batch, d, c, inputs, command, d.leakyReluPipeline);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(leaky_relu_f32)(xu_int dst, xu_int x, xu_int slope_bits) {
    return leaky_relu_f32_impl(-1, dst, x, slope_bits);
}
xu_int XM_API(batch_leaky_relu_f32)(xu_int batch, xu_int dst, xu_int x, xu_int slope_bits) {
    return leaky_relu_f32_impl(batch < 0 ? 0 : batch, dst, x, slope_bits);
}

static xu_int tanh_f32_impl(xu_int bh, xu_int dst, xu_int xh) { @autoreleasepool {
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *x = lookup(xh, MATRIX_F32);
    if (!c || !x) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) {
        xu_int berr = 0;
        batch = lookup_batch_for(bh, c, &berr);
        if (!batch) RETURN(berr);
    }
    if (x.owner != c.owner) RETURN(XM_DEVICE);
    if (c.rows != x.rows || c.columns != x.columns) RETURN(XM_SHAPE);
    if (c == x) RETURN(XM_ALIAS);
    NSArray<XMBuffer *> *inputs = @[x];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || x.poisoned) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, x)) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    @try {
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) RETURN(XM_COMMAND);
        uint32_t rows = (uint32_t)c.rows, cols = (uint32_t)c.columns;
        uint32_t xs = (uint32_t)(x.rowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
        NSUInteger maxT = d.tanhPipeline.maxTotalThreadsPerThreadgroup;
        NSUInteger tx = MIN((NSUInteger)16, maxT);
        NSUInteger ty = MIN((NSUInteger)16, maxT / MAX((NSUInteger)1, tx));
        [enc setComputePipelineState:d.tanhPipeline];
        [enc setBuffer:x.memory offset:0 atIndex:0];
        [enc setBuffer:c.memory offset:0 atIndex:1];
        [enc setBytes:&rows length:sizeof(rows) atIndex:2];
        [enc setBytes:&cols length:sizeof(cols) atIndex:3];
        [enc setBytes:&xs length:sizeof(xs) atIndex:4];
        [enc setBytes:&ds length:sizeof(ds) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((cols + tx - 1) / tx, (rows + ty - 1) / ty, 1)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
        [enc endEncoding];
    } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    xu_int handle = finish_op(batch, d, c, inputs, command, d.tanhPipeline);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(tanh_f32)(xu_int dst, xu_int x) { return tanh_f32_impl(-1, dst, x); }
xu_int XM_API(batch_tanh_f32)(xu_int batch, xu_int dst, xu_int x) { return tanh_f32_impl(batch < 0 ? 0 : batch, dst, x); }

static xu_int adaln_f32_impl(xu_int bh, xu_int dst, xu_int xh, xu_int sch, xu_int shh, xu_int eps_bits) { @autoreleasepool {
    if (eps_bits < 0 || (xu_uint)eps_bits > UINT32_MAX) return XM_NUMERICS;
    uint32_t eb = (uint32_t)eps_bits;
    float eps = 0.0f;
    memcpy(&eps, &eb, 4);
    if (!isfinite(eps) || eps <= 0.0f) return XM_NUMERICS;
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *x = lookup(xh, MATRIX_F32),
             *sc = lookup(sch, MATRIX_F32), *sh = lookup(shh, MATRIX_F32);
    if (!c || !x || !sc || !sh) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) {
        xu_int berr = 0;
        batch = lookup_batch_for(bh, c, &berr);
        if (!batch) RETURN(berr);
    }
    if (x.owner != c.owner || sc.owner != c.owner || sh.owner != c.owner) RETURN(XM_DEVICE);
    if (c.rows != x.rows || c.columns != x.columns || x.columns == 0 ||
        (sc.rows != 1 && sc.rows != x.rows) || sc.columns != x.columns ||
        (sh.rows != 1 && sh.rows != x.rows) || sh.columns != x.columns) RETURN(XM_SHAPE);
    if (c == x || c == sc || c == sh) RETURN(XM_ALIAS);
    NSArray<XMBuffer *> *inputs = @[x, sc, sh];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || x.poisoned || sc.poisoned || sh.poisoned) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, x) || !batch_normal_input(batch, sc) || !batch_normal_input(batch, sh)) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    @try {
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) RETURN(XM_COMMAND);
        uint32_t cols = (uint32_t)x.columns, xs = (uint32_t)(x.rowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
        uint32_t scs = (sc.rows == 1) ? 0u : (uint32_t)(sc.rowBytes / 4);
        uint32_t shs = (sh.rows == 1) ? 0u : (uint32_t)(sh.rowBytes / 4);
        NSUInteger tg = ai_row_tg_width(d.adalnPipeline);
        [enc setComputePipelineState:d.adalnPipeline];
        [enc setBuffer:x.memory offset:0 atIndex:0];
        [enc setBuffer:sc.memory offset:0 atIndex:1];
        [enc setBuffer:sh.memory offset:0 atIndex:2];
        [enc setBuffer:c.memory offset:0 atIndex:3];
        [enc setBytes:&cols length:sizeof(cols) atIndex:4];
        [enc setBytes:&xs length:sizeof(xs) atIndex:5];
        [enc setBytes:&scs length:sizeof(scs) atIndex:6];
        [enc setBytes:&shs length:sizeof(shs) atIndex:7];
        [enc setBytes:&ds length:sizeof(ds) atIndex:8];
        [enc setBytes:&eps length:sizeof(eps) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(x.rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
    } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    xu_int handle = finish_op(batch, d, c, inputs, command, d.adalnPipeline);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(adaln_f32)(xu_int dst, xu_int x, xu_int scale, xu_int shift, xu_int eps_bits) {
    return adaln_f32_impl(-1, dst, x, scale, shift, eps_bits);
}
xu_int XM_API(batch_adaln_f32)(xu_int batch, xu_int dst, xu_int x, xu_int scale, xu_int shift, xu_int eps_bits) {
    return adaln_f32_impl(batch < 0 ? 0 : batch, dst, x, scale, shift, eps_bits);
}

static xu_int bidirectional_attention_f16_impl(xu_int bh, xu_int dst, xu_int qh, xu_int kh, xu_int vh,
                                                  xu_int n_heads, xu_int n_kv_heads, xu_int scale_bits) { @autoreleasepool {
    if (n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) return XM_SHAPE;
    if (scale_bits < 0 || (xu_uint)scale_bits > UINT32_MAX) return XM_NUMERICS;
    uint32_t sb = (uint32_t)scale_bits;
    float scale = 0.0f;
    memcpy(&scale, &sb, 4);
    if (!isfinite(scale) || scale <= 0.0f) return XM_NUMERICS;
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *q = lookup(qh, MATRIX_F32),
             *k = lookup(kh, MATRIX_F16), *v = lookup(vh, MATRIX_F16);
    if (!c || !q || !k || !v) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) { xu_int berr = 0; batch = lookup_batch_for(bh, c, &berr); if (!batch) RETURN(berr); }
    if (q.owner != c.owner || k.owner != c.owner || v.owner != c.owner) RETURN(XM_DEVICE);
    if (q.columns == 0 || (q.columns % (NSUInteger)n_heads) != 0 || k.rows == 0) RETURN(XM_SHAPE);
    NSUInteger head_dim = q.columns / (NSUInteger)n_heads;
    if (c.rows != q.rows || c.columns != q.columns ||
        k.columns != (NSUInteger)n_kv_heads * head_dim ||
        v.rows != k.rows || v.columns != k.columns) RETURN(XM_SHAPE);
    if (c == q) RETURN(XM_ALIAS);
    NSArray<XMBuffer *> *inputs = @[q, k, v];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || q.poisoned || k.poisoned || v.poisoned) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, q) || !batch_f16_normal_input(batch, k) || !batch_f16_normal_input(batch, v)) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    NSUInteger tg = ai_row_tg_width(d.bidirectionalAttnF16Pipeline);
    if (head_dim > 8 * tg) RETURN(XM_SHAPE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    @try {
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) RETURN(XM_COMMAND);
        uint32_t seq_len = (uint32_t)q.rows, kv_len = (uint32_t)k.rows;
        uint32_t nh = (uint32_t)n_heads, kvm = (uint32_t)(n_heads / n_kv_heads), hd = (uint32_t)head_dim;
        uint32_t qs = (uint32_t)(q.rowBytes / 4), ks = (uint32_t)(k.rowBytes / 2);
        uint32_t vs = (uint32_t)(v.rowBytes / 2), ds = (uint32_t)(c.rowBytes / 4);
        [enc setComputePipelineState:d.bidirectionalAttnF16Pipeline];
        [enc setBuffer:q.memory offset:0 atIndex:0];
        [enc setBuffer:k.memory offset:0 atIndex:1];
        [enc setBuffer:v.memory offset:0 atIndex:2];
        [enc setBuffer:c.memory offset:0 atIndex:3];
        [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:4];
        [enc setBytes:&kv_len length:sizeof(kv_len) atIndex:5];
        [enc setBytes:&nh length:sizeof(nh) atIndex:6];
        [enc setBytes:&kvm length:sizeof(kvm) atIndex:7];
        [enc setBytes:&hd length:sizeof(hd) atIndex:8];
        [enc setBytes:&qs length:sizeof(qs) atIndex:9];
        [enc setBytes:&ks length:sizeof(ks) atIndex:10];
        [enc setBytes:&vs length:sizeof(vs) atIndex:11];
        [enc setBytes:&ds length:sizeof(ds) atIndex:12];
        [enc setBytes:&scale length:sizeof(scale) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(nh, seq_len, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
    } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    xu_int handle = finish_op(batch, d, c, inputs, command, d.bidirectionalAttnF16Pipeline);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(bidirectional_attention_f16)(xu_int dst, xu_int qh, xu_int kh, xu_int vh,
                                            xu_int n_heads, xu_int n_kv_heads, xu_int scale_bits) {
    return bidirectional_attention_f16_impl(-1, dst, qh, kh, vh, n_heads, n_kv_heads, scale_bits);
}
xu_int XM_API(batch_bidirectional_attention_f16)(xu_int batch, xu_int dst, xu_int qh, xu_int kh, xu_int vh,
                                                  xu_int n_heads, xu_int n_kv_heads, xu_int scale_bits) {
    return bidirectional_attention_f16_impl(batch < 0 ? 0 : batch, dst, qh, kh, vh, n_heads, n_kv_heads, scale_bits);
}

static xu_int rope_freqs_f32_impl(xu_int bh, xu_int dst, xu_int xh, xu_int freqh,
                                  xu_int pos_offset, xu_int head_dim, xu_int scale_bits) { @autoreleasepool {
    if (pos_offset < 0 || pos_offset > UINT32_MAX || head_dim <= 0 || (head_dim & 1) || head_dim > MATRIX_MAX_DIM) return XM_BOUNDS;
    if (scale_bits < 0 || (xu_uint)scale_bits > UINT32_MAX) return XM_NUMERICS;
    uint32_t sb = (uint32_t)scale_bits;
    float scale = 1.0f;
    memcpy(&scale, &sb, 4);
    if (!isfinite(scale)) return XM_NUMERICS;
    ENTER;
    XMMatrix *c = lookup(dst, MATRIX_F32), *x = lookup(xh, MATRIX_F32), *freqs = lookup(freqh, MATRIX_F32);
    if (!c || !x || !freqs) RETURN(XM_HANDLE);
    XMBatch *batch = nil;
    if (bh >= 0) {
        xu_int berr = 0;
        batch = lookup_batch_for(bh, c, &berr);
        if (!batch) RETURN(berr);
    }
    if (x.owner != c.owner || freqs.owner != c.owner) RETURN(XM_DEVICE);
    NSUInteger half_d = (NSUInteger)(head_dim >> 1);
    if (c.rows != x.rows || c.columns != x.columns || (x.columns % (NSUInteger)head_dim) != 0 ||
        freqs.rows != 1 || freqs.columns != half_d) RETURN(XM_SHAPE);
    if (c == x || c == freqs) RETURN(XM_ALIAS);
    NSArray<XMBuffer *> *inputs = @[x, freqs];
    if (!op_can_access(batch, c, inputs)) RETURN(XM_BUSY);
    if (c.poisoned || x.poisoned || freqs.poisoned) RETURN(XM_COMMAND);
    if (!batch_normal_input(batch, x) || !batch_normal_input(batch, freqs)) RETURN(XM_NUMERICS);
    XMDevice *d = c.owner;
    if (!c.words) RETURN(finish_op(batch, d, c, inputs, nil, nil));
    if (!ensure_audio_pipelines(d)) RETURN(XM_PIPELINE);
    id<MTLCommandBuffer> command = (batch && batch.command) ? batch.command : [d.queue commandBuffer];
    if (!command) RETURN(XM_COMMAND);
    @try {
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) RETURN(XM_COMMAND);
        uint32_t seq_len = (uint32_t)c.rows, hd = (uint32_t)head_dim;
        uint32_t nh = (uint32_t)(c.columns / hd);
        uint32_t xs = (uint32_t)(x.rowBytes / 4), ds = (uint32_t)(c.rowBytes / 4);
        uint32_t poff = (uint32_t)pos_offset;
        uint32_t half_u = (uint32_t)half_d;
        NSUInteger tx = MIN((NSUInteger)MAX(1u, MIN(half_u, 64u)), d.ropeFreqsPipeline.maxTotalThreadsPerThreadgroup);
        [enc setComputePipelineState:d.ropeFreqsPipeline];
        [enc setBuffer:x.memory offset:0 atIndex:0];
        [enc setBuffer:freqs.memory offset:0 atIndex:1];
        [enc setBuffer:c.memory offset:0 atIndex:2];
        [enc setBytes:&seq_len length:sizeof(seq_len) atIndex:3];
        [enc setBytes:&nh length:sizeof(nh) atIndex:4];
        [enc setBytes:&hd length:sizeof(hd) atIndex:5];
        [enc setBytes:&xs length:sizeof(xs) atIndex:6];
        [enc setBytes:&ds length:sizeof(ds) atIndex:7];
        [enc setBytes:&poff length:sizeof(poff) atIndex:8];
        [enc setBytes:&scale length:sizeof(scale) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((half_u + tx - 1) / tx, nh, seq_len)
            threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
        [enc endEncoding];
    } @catch (NSException *exception) { (void)exception; RETURN(XM_PIPELINE); }
    xu_int handle = finish_op(batch, d, c, inputs, command, d.ropeFreqsPipeline);
    if (handle >= 0) c.numberClass = MATRIX_CLASS_UNKNOWN;
    RETURN(handle);
} }

xu_int XM_API(rope_freqs_f32)(xu_int dst, xu_int xh, xu_int freqh, xu_int pos_offset, xu_int head_dim, xu_int scale_bits) {
    return rope_freqs_f32_impl(-1, dst, xh, freqh, pos_offset, head_dim, scale_bits);
}
xu_int XM_API(batch_rope_freqs_f32)(xu_int batch, xu_int dst, xu_int xh, xu_int freqh, xu_int pos_offset, xu_int head_dim, xu_int scale_bits) {
    return rope_freqs_f32_impl(batch < 0 ? 0 : batch, dst, xh, freqh, pos_offset, head_dim, scale_bits);
}
