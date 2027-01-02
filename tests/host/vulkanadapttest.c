// SPDX-License-Identifier: GPL-3.0-or-later
// With Vulkan headers installed, run without a driver:
// cc -std=gnu11 -pthread tests/host/vulkanadapttest.c -o build/host/vulkanadapttest
#include <assert.h>
#include <semaphore.h>
#include <time.h>

#include "../../gpu/host/vulkan_adapt.c"

static unsigned calls, seen;

static void VKAPI_CALL barriers(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                                VkDependencyFlags flags, uint32_t nm, const VkMemoryBarrier* m,
                                uint32_t nb, const VkBufferMemoryBarrier* b, uint32_t n,
                                const VkImageMemoryBarrier* images) {
    const unsigned sizes[] = {16, 1, 2, 1};
    assert(calls < 4 && n == sizes[calls]);
    assert(flags == VK_DEPENDENCY_BY_REGION_BIT && !nm && !nb);
    assert(src == (calls == 2 ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT));
    assert(dst == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    for (unsigned i = 0; i < n; i++) {
        assert(H(images[i].image) == ++seen);
        assert(images[i].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        assert(images[i].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
    }
    calls++;
}

static const VkWriteDescriptorSet* original;
static void VKAPI_CALL writes(VkDevice dev, uint32_t nw, const VkWriteDescriptorSet* w,
                              uint32_t nc, const VkCopyDescriptorSet* copies) {
    assert(!nc && !copies);
    assert((nw == 1) == (w == original));
    assert(w[0].pImageInfo == original[0].pImageInfo);
    for (unsigned i = 1; i < nw; i++) {
        assert(w[i].pImageInfo != original[i].pImageInfo);
        assert(w[i].pImageInfo[0].imageLayout == VK_IMAGE_LAYOUT_GENERAL);
        assert(w[i].pImageInfo[1].imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    }
    calls++;
}

// Check the last representable bit, and the next write in the large-batch path.
static void VKAPI_CALL sparse_writes(VkDevice dev, uint32_t nw, const VkWriteDescriptorSet* w,
                                     uint32_t nc, const VkCopyDescriptorSet* copies) {
    assert((nw == 64 || nw == 65) && !nc && !copies && w != original);
    for (unsigned i = 0; i < nw; i++) {
        assert(w[i].dstBinding == i);
        if (i == 31 || i >= 63) {
            assert(w[i].pImageInfo != original[i].pImageInfo);
            assert(w[i].pImageInfo[0].imageLayout == VK_IMAGE_LAYOUT_GENERAL);
            assert(w[i].pImageInfo[1].imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        } else {
            assert(w[i].pImageInfo == original[i].pImageInfo);
        }
    }
    calls++;
}

// A worker can retire a buffer that another recorder last used, and the driver
// can return the very same handle on the next allocation.
static void* retire(void* handle) {
    forget_command((VkCommandBuffer)handle);
    return NULL;
}

static void handle_reuse(void) {
    Command* old = calloc(1, sizeof *old);
    Command* replacement = calloc(1, sizeof *replacement);
    VkCommandBuffer cb = (VkCommandBuffer)replacement;
    map_put(&commands, H(cb), old);
    assert(command_of(cb) == old);
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, retire, cb));
    assert(!pthread_join(thread, NULL));
    map_put(&commands, H(cb), replacement);
    CmdSetCullMode(cb, VK_CULL_MODE_BACK_BIT);
    assert(replacement->state.cull == VK_CULL_MODE_BACK_BIT);
    forget_command(cb);
}

static VkResult VKAPI_CALL compile_variant(VkDevice device, VkPipelineCache cache, uint32_t count,
                                            const VkGraphicsPipelineCreateInfo* info,
                                            const VkAllocationCallbacks* alloc, VkPipeline* out) {
    assert(count == 1 && cache == VK_NULL_HANDLE);
    calls++;
    *out = (VkPipeline)(uintptr_t)(1 + info->pRasterizationState->cullMode);
    return VK_SUCCESS;
}

static void* record(void* arg) {
    Pipe* pipe = arg;
    for (unsigned i = 0; i < 10000; i++) {
        State state = {.cull = i % 3, .depth_test = i % 2};
        assert(H(variant(pipe, &state)) == 1 + state.cull);
    }
    return NULL;
}

static void concurrent_variants(void) {
    Device device = {.CreateGraphicsPipelines = compile_variant};
    VkPipelineRasterizationStateCreateInfo raster = {0};
    Pipe pipe = {.device = &device, .dynamic = D_CULL, .lock = PTHREAD_MUTEX_INITIALIZER};
    pipe.info.pRasterizationState = &raster;
    pthread_t threads[4];
    calls = 0;
    for (unsigned i = 0; i < 4; i++) assert(!pthread_create(&threads[i], NULL, record, &pipe));
    for (unsigned i = 0; i < 4; i++) assert(!pthread_join(threads[i], NULL));
    assert(calls == 3);
    for (Variant* v = pipe.variants; v;) {
        Variant* next = v->next;
        free(v);
        v = next;
    }
    pthread_mutex_destroy(&pipe.lock);
}

static unsigned binds;
static void VKAPI_CALL bind_variant(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline p) {
    assert(point == VK_PIPELINE_BIND_POINT_GRAPHICS);
    assert(H(p) == (binds == 1 ? 3 : 1));
    binds++;
}

static void repeated_draws(void) {
    Device device = {.CreateGraphicsPipelines = compile_variant, .CmdBindPipeline = bind_variant};
    VkPipelineRasterizationStateCreateInfo raster = {0};
    Pipe pipe = {.device = &device, .dynamic = D_CULL, .lock = PTHREAD_MUTEX_INITIALIZER};
    pipe.info.pRasterizationState = &raster;
    Command* c = calloc(1, sizeof *c);
    c->device = &device;
    VkCommandBuffer cb = (VkCommandBuffer)c;
    map_put(&commands, H(cb), c);
    map_put(&pipes, H(&pipe), &pipe);
    calls = 0;
    for (unsigned i = 0; i < 100; i++) {
        CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)&pipe);
        CmdSetCullMode(cb, VK_CULL_MODE_NONE);
        CmdSetDepthTestEnable(cb, i % 2);
        before_draw(cb, c);
    }
    assert(binds == 1 && calls == 1);
    CmdSetCullMode(cb, VK_CULL_MODE_BACK_BIT);
    before_draw(cb, c);
    assert(binds == 2 && calls == 2);
    reset_state(c);
    CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)&pipe);
    before_draw(cb, c);
    assert(binds == 3 && calls == 2);
    forget_command(cb);
    map_take(&pipes, H(&pipe));
    for (Variant* v = pipe.variants; v;) {
        Variant* next = v->next;
        free(v);
        v = next;
    }
    pthread_mutex_destroy(&pipe.lock);
}

// Two recordings whose begins and ends of a render pass wait in the driver while they are armed.
typedef struct {
    Command command;
    uint32_t view_mask;  // tells the render passes of two renderings apart
    int end, armed;
    sem_t entered, go;
} Recording;

static void in_driver(VkCommandBuffer cb) {
    Recording* r = (Recording*)cb;
    if (!r->armed) return;
    sem_post(&r->entered);
    sem_wait(&r->go);
}

static void VKAPI_CALL begin_pass(VkCommandBuffer cb, const VkRenderPassBeginInfo* b,
                                  const VkSubpassBeginInfo* s) {
    calls++;
    in_driver(cb);
}

static void VKAPI_CALL end_pass(VkCommandBuffer cb, const VkSubpassEndInfo* e) {
    calls++;
    in_driver(cb);
}

static VkResult make_result;
static VkResult VKAPI_CALL make_pass(VkDevice dev, const VkRenderPassCreateInfo2* info,
                                     const VkAllocationCallbacks* alloc, VkRenderPass* out) {
    *out = (VkRenderPass)(uintptr_t)1;
    return make_result;
}

static void VKAPI_CALL drop_pass(VkDevice dev, VkRenderPass pass, const VkAllocationCallbacks* a) {
    assert(H(pass) == 1);
}

static VkResult VKAPI_CALL make_framebuffer(VkDevice dev, const VkFramebufferCreateInfo* info,
                                            const VkAllocationCallbacks* alloc, VkFramebuffer* out) {
    *out = (VkFramebuffer)(uintptr_t)1;
    return VK_SUCCESS;
}

static void VKAPI_CALL drop_framebuffer(VkDevice dev, VkFramebuffer f, const VkAllocationCallbacks* a) {}

static void begin_rendering(Recording* r) {
    VkRenderingInfo info = {.renderArea.extent = {1, 1}, .layerCount = 1, .viewMask = r->view_mask};
    CmdBeginRendering((VkCommandBuffer)r, &info);
}

// Records what the recording is armed for, a begin or an end.
static void* record_armed(void* arg) {
    Recording* r = arg;
    if (r->end) {
        CmdEndRendering((VkCommandBuffer)r);
    } else {
        begin_rendering(r);
    }
    return NULL;
}

static int enters(Recording* r, int ms) {
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_nsec += ms % 1000 * 1000000L;
    until.tv_sec += ms / 1000 + until.tv_nsec / 1000000000L;
    until.tv_nsec %= 1000000000L;
    return !sem_timedwait(&r->entered, &until);
}

// While one thread is in the driver's begin or end of a render pass, another enters neither of
// that pass, and enters both of another pass.
static void renderings_one_at_a_time(void) {
    Device device = {.lock = PTHREAD_MUTEX_INITIALIZER, .CreateRenderPass2 = make_pass,
                     .CreateFramebuffer = make_framebuffer, .DestroyFramebuffer = drop_framebuffer,
                     .CmdBeginRenderPass2 = begin_pass, .CmdEndRenderPass2 = end_pass};
    for (unsigned form = 0; form < 8; form++) {
        const int same = !(form & 4);
        Recording* r[2];
        for (unsigned i = 0; i < 2; i++) {
            r[i] = calloc(1, sizeof *r[i]);
            r[i]->command.device = &device;
            r[i]->view_mask = same ? 0 : i;
            r[i]->end = form >> i & 1;
            sem_init(&r[i]->entered, 0, 0);
            sem_init(&r[i]->go, 0, 0);
            map_put(&commands, H(r[i]), &r[i]->command);
            if (r[i]->end) begin_rendering(r[i]);
            r[i]->armed = 1;
        }
        pthread_t threads[2];
        assert(!pthread_create(&threads[0], NULL, record_armed, r[0]));
        assert(enters(r[0], 10000));
        assert(!pthread_create(&threads[1], NULL, record_armed, r[1]));
        assert(enters(r[1], same ? 50 : 10000) == !same);
        sem_post(&r[0]->go);
        if (same) assert(enters(r[1], 10000));
        sem_post(&r[1]->go);
        for (unsigned i = 0; i < 2; i++) {
            assert(!pthread_join(threads[i], NULL));
            map_take(&commands, H(r[i]));
            free(r[i]->command.framebuffers);
            sem_destroy(&r[i]->entered);
            sem_destroy(&r[i]->go);
        }
        // The command cache of this thread may name them: a new epoch, then free them.
        atomic_fetch_add_explicit(&command_epoch, 1, memory_order_release);
        free(r[0]);
        free(r[1]);
    }

    // A rendering whose render pass cannot be made records neither a begin nor an end.
    Recording failed = {.command.device = &device, .view_mask = 2};
    map_put(&commands, H(&failed), &failed.command);
    make_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    calls = 0;
    begin_rendering(&failed);
    CmdEndRendering((VkCommandBuffer)&failed);
    assert(!calls && !failed.command.rendering);
    make_result = VK_SUCCESS;
    map_take(&commands, H(&failed));
    atomic_fetch_add_explicit(&command_epoch, 1, memory_order_release);

    for (unsigned i = 0; i < PASS_BUCKETS; ++i) {
        for (PassEntry* e = device.pass_buckets[i]; e;) {
            PassEntry* next = e->next;
            pthread_mutex_destroy(&e->recording);
            free(e->key);
            free(e);
            e = next;
        }
    }
}

static VkResult VKAPI_CALL submit(VkQueue q, uint32_t n, const VkSubmitInfo* s, VkFence fence) {
    assert(H(fence) == 42);
    for (unsigned i = 0; i < n; i++) {
        const VkTimelineSemaphoreSubmitInfo* t = s[i].pNext;
        assert(t->waitSemaphoreValueCount == i && s[i].waitSemaphoreCount == i);
        assert(t->signalSemaphoreValueCount == 1 && s[i].signalSemaphoreCount == 1);
        assert(s[i].commandBufferCount == 2);
        for (unsigned j = 0; j < i; j++) {
            assert(H(s[i].pWaitSemaphores[j]) == 10 + j);
            assert(s[i].pWaitDstStageMask[j] == VK_PIPELINE_STAGE_TRANSFER_BIT);
            assert(t->pWaitSemaphoreValues[j] == 100 + j);
        }
        assert(H(s[i].pSignalSemaphores[0]) == 10 + i);
        assert(t->pSignalSemaphoreValues[0] == 100 + i);
        for (unsigned j = 0; j < 2; j++)
            assert(H(s[i].pCommandBuffers[j]) == 20 + i + j);
    }
    return VK_SUCCESS;
}

static void submissions(void) {
    Device device = {.QueueSubmit = submit};
    VkQueue q = (VkQueue)&device;
    map_put(&queues, H(q), &device);
    VkSubmitInfo2 s[7] = {0};
    VkSemaphoreSubmitInfo sem[7] = {0};
    VkCommandBufferSubmitInfo cmd[8] = {0};
    for (unsigned i = 0; i < 8; i++) cmd[i].commandBuffer = (VkCommandBuffer)(uintptr_t)(20 + i);
    for (unsigned i = 0; i < 7; i++) {
        sem[i].semaphore = (VkSemaphore)(uintptr_t)(10 + i);
        sem[i].value = 100 + i;
        sem[i].stageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        s[i].waitSemaphoreInfoCount = i;
        s[i].pWaitSemaphoreInfos = sem;
        s[i].signalSemaphoreInfoCount = 1;
        s[i].pSignalSemaphoreInfos = sem + i;
        s[i].commandBufferInfoCount = 2;
        s[i].pCommandBufferInfos = cmd + i;
    }
    for (unsigned n = 0; n <= 7; n++)
        assert(QueueSubmit2(q, n, s, (VkFence)(uintptr_t)42) == VK_SUCCESS);
    map_take(&queues, H(q));
}

static unsigned fail_mode = 0, draws_seen = 0, binds_seen = 0;

static VkResult VKAPI_CALL fail_compile(VkDevice dev_, VkPipelineCache cache_, uint32_t cnt_,
                                        const VkGraphicsPipelineCreateInfo* inf_,
                                        const VkAllocationCallbacks* alloc_, VkPipeline* out_) {
    (void)dev_; (void)alloc_;
    assert(cnt_ == 1 && cache_ == VK_NULL_HANDLE);
    if (fail_mode == 1 || (fail_mode == 2 && inf_->pRasterizationState->cullMode != 0))
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out_ = (VkPipeline)(uintptr_t)(10 + inf_->pRasterizationState->cullMode);
    return VK_SUCCESS;
}

static void VKAPI_CALL rec_bind(VkCommandBuffer cb_, VkPipelineBindPoint pt_, VkPipeline p_) {
    (void)cb_; (void)pt_; (void)p_;
    binds_seen++;
}

static void VKAPI_CALL rec_draw(VkCommandBuffer cb_, uint32_t a_, uint32_t b_, uint32_t c_, uint32_t d_) {
    (void)cb_; (void)a_; (void)b_; (void)c_; (void)d_;
    draws_seen++;
}

static VkResult VKAPI_CALL ok_end(VkCommandBuffer cb_) {
    (void)cb_;
    return VK_SUCCESS;
}

static void VKAPI_CALL dummy_next_fn(void) {}
static PFN_vkVoidFunction VKAPI_CALL stub_gipa(VkInstance inst, const char* name) {
    (void)inst;
    (void)name;
    return dummy_next_fn;
}

static uint32_t stub_pd_api;
static uint32_t stub_pd_vendor, stub_pd_driver;
static const char* stub_pd_name;
static VkResult stub_enum_result = VK_SUCCESS;
static int stub_incomplete_list_once = 0;
static PFN_vkVoidFunction VKAPI_CALL stub_gdpa(VkDevice dev, const char* name) {
    (void)dev;
    (void)name;
    return dummy_next_fn;
}
static VkResult VKAPI_CALL stub_enum_pd(VkInstance inst, uint32_t* count, VkPhysicalDevice* out) {
    if (stub_enum_result != VK_SUCCESS) return stub_enum_result;
    if (!out) {
        *count = 1;
        return VK_SUCCESS;
    }
    if (stub_incomplete_list_once) {
        stub_incomplete_list_once = 0;
        *count = 0;
        return VK_INCOMPLETE;
    }
    if (*count >= 1) out[0] = (VkPhysicalDevice)((uintptr_t)inst + 0x1000);
    *count = 1;
    return VK_SUCCESS;
}
static void VKAPI_CALL stub_pd_props(VkPhysicalDevice pd, VkPhysicalDeviceProperties* props) {
    (void)pd;
    memset(props, 0, sizeof *props);
    props->apiVersion = stub_pd_api;
    props->vendorID = stub_pd_vendor;
    props->driverVersion = stub_pd_driver;
    if (stub_pd_name) strcpy(props->deviceName, stub_pd_name);
}
static VkResult VKAPI_CALL stub_enum_dev_exts(VkPhysicalDevice pd, const char* layer, uint32_t* n,
                                              VkExtensionProperties* exts) {
    (void)pd;
    (void)layer;
    (void)exts;
    *n = 0;
    return VK_SUCCESS;
}

static uint32_t fb_test_created, fb_test_destroyed;
static VkResult VKAPI_CALL fb_test_create(VkDevice dev, const VkFramebufferCreateInfo* fi,
                                          const VkAllocationCallbacks* a, VkFramebuffer* out) {
    (void)dev;
    (void)fi;
    (void)a;
    *out = (VkFramebuffer)(uintptr_t)(0x5000 + ++fb_test_created);
    return VK_SUCCESS;
}
static void VKAPI_CALL fb_test_destroy(VkDevice dev, VkFramebuffer fb,
                                       const VkAllocationCallbacks* a) {
    (void)dev;
    (void)fb;
    (void)a;
    fb_test_destroyed++;
}
static void VKAPI_CALL fb_test_noop_destroy_view(VkDevice dev, VkImageView v,
                                                 const VkAllocationCallbacks* a) {
    (void)dev;
    (void)v;
    (void)a;
}

static _Atomic int uds_conc_entered, uds_conc_release, uds_conc_finished, uds_conc_submits;

static void VKAPI_CALL mock_blocking_uds(VkDevice dev, uint32_t nw, const VkWriteDescriptorSet* w,
                                         uint32_t nc, const VkCopyDescriptorSet* c) {
    (void)dev; (void)nw; (void)w; (void)nc; (void)c;
    atomic_store_explicit(&uds_conc_entered, 1, memory_order_release);
    while (!atomic_load_explicit(&uds_conc_release, memory_order_acquire))
        nanosleep(&(struct timespec){0, 1000000}, NULL);
    atomic_store_explicit(&uds_conc_finished, 1, memory_order_release);
}

static VkResult VKAPI_CALL mock_conc_submit(VkQueue q, uint32_t n, const VkSubmitInfo* s,
                                            VkFence fence) {
    (void)q; (void)n; (void)s; (void)fence;
    assert(atomic_load_explicit(&uds_conc_finished, memory_order_acquire) == 1);
    atomic_fetch_add_explicit(&uds_conc_submits, 1, memory_order_acq_rel);
    return VK_SUCCESS;
}

static unsigned mock_compute_pipe_calls, mock_gfx_pipe_calls;

static VkResult VKAPI_CALL mock_create_compute_pipes(VkDevice dev, VkPipelineCache cache,
                                                     uint32_t n,
                                                     const VkComputePipelineCreateInfo* infos,
                                                     const VkAllocationCallbacks* alloc,
                                                     VkPipeline* out) {
    (void)dev; (void)cache; (void)infos; (void)alloc;
    mock_compute_pipe_calls += n;
    for (uint32_t i = 0; i < n; i++) out[i] = (VkPipeline)(uintptr_t)(0x7000 + mock_compute_pipe_calls + i);
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL mock_create_gfx_pipes(VkDevice dev, VkPipelineCache cache, uint32_t n,
                                                 const VkGraphicsPipelineCreateInfo* infos,
                                                 const VkAllocationCallbacks* alloc,
                                                 VkPipeline* out) {
    (void)dev; (void)cache; (void)infos; (void)alloc;
    mock_gfx_pipe_calls += n;
    for (uint32_t i = 0; i < n; i++) out[i] = (VkPipeline)(uintptr_t)(0x7100 + mock_gfx_pipe_calls + i);
    return VK_SUCCESS;
}

static void* conc_submit_worker(void* arg) {
    VkQueue q = (VkQueue)arg;
    assert(QueueSubmit2(q, 0, NULL, VK_NULL_HANDLE) == VK_SUCCESS);
    return NULL;
}

static unsigned mock_uds_flush_calls;
static void VKAPI_CALL mock_count_uds(VkDevice dev, uint32_t nw, const VkWriteDescriptorSet* w,
                                      uint32_t nc, const VkCopyDescriptorSet* c) {
    (void)dev; (void)nw; (void)w; (void)nc; (void)c;
    mock_uds_flush_calls++;
}

static VkDescriptorImageInfo observed[65536];
static unsigned image_writes, image_slots, counter_reads;
static unsigned complete_at_count;
static uint64_t completed, complete_after_write;
static VkResult counter_result, submit_result;

static VkResult VKAPI_CALL alloc_array(VkDevice dev, const VkDescriptorSetAllocateInfo* info,
                                       VkDescriptorSet* sets) {
    assert(info->descriptorSetCount == 1);
    sets[0] = (VkDescriptorSet)(uintptr_t)0x9822;
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL reset_array(VkDevice dev, VkDescriptorPool pool, VkDescriptorPoolResetFlags f) {
    return VK_SUCCESS;
}

static VkResult VKAPI_CALL make_progress(VkDevice dev, const VkSemaphoreCreateInfo* info,
                                         const VkAllocationCallbacks* a, VkSemaphore* out) {
    *out = (VkSemaphore)(uintptr_t)0x9833;
    return VK_SUCCESS;
}

static void VKAPI_CALL drop_progress(VkDevice dev, VkSemaphore sem, const VkAllocationCallbacks* a) {}

static VkResult VKAPI_CALL read_progress(VkDevice dev, VkSemaphore sem, uint64_t* value) {
    assert(H(sem) == 0x9833);
    counter_reads++;
    *value = completed;
    return counter_result;
}

static VkResult VKAPI_CALL submit_array(VkQueue q, uint32_t n, const VkSubmitInfo* s, VkFence fence) {
    Device* d = map_get(&queues, H(q));
    if (n && may_read_arrays(d, s[0].commandBufferCount, s[0].pCommandBuffers))
        assert(array_progress(d) != UDS_IDLE);
    return submit_result;
}

static VkResult VKAPI_CALL begin_array(VkCommandBuffer cb, const VkCommandBufferBeginInfo* info) {
    return VK_SUCCESS;
}
static void VKAPI_CALL execute_array(VkCommandBuffer cb, uint32_t n, const VkCommandBuffer* buffers) {}
static void VKAPI_CALL bind_array(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline pipe) {}

static void VKAPI_CALL write_array(VkDevice dev, uint32_t nw, const VkWriteDescriptorSet* w,
                                   uint32_t nc, const VkCopyDescriptorSet* c) {
    for (uint32_t i = 0; i < nw; ++i) {
        if (w[i].descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) continue;
        assert(w[i].dstArrayElement + w[i].descriptorCount <= 65536);
        image_writes++;
        image_slots += w[i].descriptorCount;
        memcpy(observed + w[i].dstArrayElement, w[i].pImageInfo, w[i].descriptorCount * sizeof *observed);
    }
    for (uint32_t i = 0; i < nc; ++i) observed[c[i].dstArrayElement] = observed[c[i].srcArrayElement];
    if (complete_after_write && image_writes >= complete_at_count) {
        completed = complete_after_write;
        complete_after_write = 0;
        complete_at_count = 0;
    }
}

static VkDescriptorUpdateTemplateEntry ranges[UDS_TEMPLATE_MAX];
static unsigned range_count, made_templates, destroyed_templates;
static int fail_template;
static VkResult VKAPI_CALL make_template(VkDevice dev, const VkDescriptorUpdateTemplateCreateInfo* ci,
                                         const VkAllocationCallbacks* a, VkDescriptorUpdateTemplate* out) {
    assert(H(ci->descriptorSetLayout) == 0x9812 && ci->descriptorUpdateEntryCount <= UDS_TEMPLATE_MAX);
    assert(ci->templateType == VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET);
    if (fail_template) return VK_ERROR_OUT_OF_HOST_MEMORY;
    assert(made_templates == destroyed_templates);
    ++made_templates;
    range_count = ci->descriptorUpdateEntryCount;
    memcpy(ranges, ci->pDescriptorUpdateEntries, range_count * sizeof *ranges);
    *out = (VkDescriptorUpdateTemplate)(uintptr_t)0x9813;
    return VK_SUCCESS;
}

static void VKAPI_CALL use_template(VkDevice dev, VkDescriptorSet set, VkDescriptorUpdateTemplate update,
                                    const void* data) {
    assert(H(update) == 0x9813 && H(set) == 0x9822);
    for (unsigned i = 0; i < range_count; ++i) {
        VkDescriptorUpdateTemplateEntry e = ranges[i];
        assert(!e.dstBinding && e.stride == sizeof(VkDescriptorImageInfo));
        VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, e.dstBinding,
            e.dstArrayElement, e.descriptorCount, e.descriptorType, (const void*)((const char*)data + e.offset)};
        write_array(dev, 1, &w, 0, NULL);
    }
}

static void VKAPI_CALL drop_template(VkDevice dev, VkDescriptorUpdateTemplate update, const VkAllocationCallbacks* a) {
    assert(H(update) == 0x9813 && made_templates == destroyed_templates + 1);
    ++destroyed_templates;
}

static void VKAPI_CALL drop_layout(VkDevice dev, VkDescriptorSetLayout layout, const VkAllocationCallbacks* a) {
    assert(H(layout) == 0x9812 && made_templates == destroyed_templates);
}

static VkResult VKAPI_CALL create_array_layout(VkDevice dev, const VkDescriptorSetLayoutCreateInfo* ci,
                                               const VkAllocationCallbacks* a, VkDescriptorSetLayout* out) {
    *out = (VkDescriptorSetLayout)(uintptr_t)0x9812;
    return VK_SUCCESS;
}

static _Atomic unsigned split_seen[16];
static pthread_t split_caller;
static _Atomic unsigned split_helped;
static void VKAPI_CALL write_separate(VkDevice dev, uint32_t n, const VkWriteDescriptorSet* w,
                                      uint32_t copies, const VkCopyDescriptorSet* c) {
    assert(!copies && n);
    if (!pthread_equal(pthread_self(), split_caller)) ++split_helped;
    for (unsigned i = 0; i < n; ++i) {
        assert(w[i].dstArrayElement < 16 && w[i].descriptorCount == 1);
        ++split_seen[w[i].dstArrayElement];
    }
}

static void parallel_images(Device* d, VkWriteDescriptorSet init) {
    VkDescriptorSetLayoutBinding binding = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 65536, VK_SHADER_STAGE_FRAGMENT_BIT};
    VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo f = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, NULL, 1, &flags};
    VkDescriptorSetLayoutCreateInfo ci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &f,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, 1, &binding};
    VkDescriptorSetLayout layout;
    d->CreateDescriptorSetLayout = create_array_layout;
    VkWriteDescriptorSet w[16];
    for (unsigned i = 0; i < 16; ++i) {
        w[i] = init;
        w[i].dstArrayElement = i;
        w[i].descriptorCount = 1;
    }
    assert(CreateDescriptorSetLayout(d->handle, &ci, NULL, &layout) == VK_SUCCESS);
    assert(!independent_uds(d, 2, w));
    flags |= VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT | VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    assert(CreateDescriptorSetLayout(d->handle, &ci, NULL, &layout) == VK_SUCCESS);
    assert(!independent_uds(d, 2, w));
    flags &= ~VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    assert(CreateDescriptorSetLayout(d->handle, &ci, NULL, &layout) == VK_SUCCESS);
    assert(!independent_uds(d, 1, w) && independent_uds(d, 16, w));
    w[0].descriptorCount = 2;
    assert(!independent_uds(d, 2, w));
    w[0].descriptorCount = 1;
    w[1].dstArrayElement = 65536;
    assert(!independent_uds(d, 2, w));
    w[1].dstArrayElement = 1;
    w[1].dstBinding = 1;
    assert(!independent_uds(d, 2, w));
    w[1].dstBinding = 0;
    w[1].dstSet = VK_NULL_HANDLE;
    assert(!independent_uds(d, 2, w));
    w[1].dstSet = init.dstSet;
    d->worker.failed = 1;
    assert(!independent_uds(d, 2, w));
    d->worker.failed = 0;
    split_caller = pthread_self();
    d->UpdateDescriptorSets = write_separate;
    for (int i = 0; i < 3; i++) d->split_trials[i] = (UdsTrial){.samples = 2 * UDS_SAMPLES, .use_fast = 1};
    for (unsigned i = 1; i <= 300; ++i) {
        unsigned n = 2 + (i - 1) % 15;
        send_uds(d, n, w);
        assert(!d->worker.n && !d->worker.writes && split_helped == i);
        assert(split_seen[0] == i && split_seen[n - 1] == (i - 1) / 15 * (17 - n) + 1);
    }
    assert(d->stat_split_calls == 300 && d->stat_split_writes == 2700);
    for (unsigned i = 0; i < 16; ++i) assert(split_seen[i] == 20 * (i ? 16 - i : 15));
    d->UpdateDescriptorSets = write_array;
    puts("Vulkan adapter: independent host ranges, layout eligibility and worker completion passed");
}

static void sparse_images(Device* d, VkDescriptorSet set, unsigned n, unsigned step, uintptr_t base,
                          unsigned expected, unsigned slots) {
    image_writes = image_slots = counter_reads = 0;
    for (unsigned i = n; i > 0; --i) {
        VkDescriptorImageInfo value = {VK_NULL_HANDLE, (VkImageView)(base + i), VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, (i - 1) * step,
                                  1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &value};
        UpdateDescriptorSets(d->handle, 1, &w, 0, NULL);
    }
    flush_uds(d);
    assert(image_writes == expected && image_slots == slots);
    for (unsigned i = 0; i < n; ++i) {
        assert(H(observed[i * step].imageView) == base + i + 1);
        assert(observed[i * step].imageLayout == VK_IMAGE_LAYOUT_GENERAL);
    }
}

static void bindless_images(void) {
    Device d = {.handle = (VkDevice)(uintptr_t)0x9800, .coalesce_uds = 1,
                .uds_lock = PTHREAD_MUTEX_INITIALIZER, .AllocateDescriptorSets = alloc_array,
                .ResetDescriptorPool = reset_array, .CreateSemaphore = make_progress,
                .DestroySemaphore = drop_progress, .GetSemaphoreCounterValue = read_progress,
                .BeginCommandBuffer = begin_array, .CmdExecuteCommands = execute_array, .CmdBindPipeline = bind_array,
                .QueueSubmit = submit_array, .UpdateDescriptorSets = write_array,
                .DestroyImageView = fb_test_noop_destroy_view};
    VkQueue q = (VkQueue)(uintptr_t)0x9801, other = (VkQueue)(uintptr_t)0x9802;
    map_put(&devices, H(d.handle), &d);
    map_put(&queues, H(q), &d);
    map_put(&queues, H(other), &d);
    VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL,
                                      (VkDescriptorPool)(uintptr_t)0x9811, 1};
    VkDescriptorSetLayout layout = (VkDescriptorSetLayout)(uintptr_t)0x9812;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set;
    assert(AllocateDescriptorSets(d.handle, &ai, &set) == VK_SUCCESS);
    VkDescriptorImageInfo* fill = calloc(65536, sizeof *fill);
    for (unsigned i = 0; i < 65536; ++i)
        fill[i] = (VkDescriptorImageInfo){VK_NULL_HANDLE, (VkImageView)(uintptr_t)7,
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet init = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 65536,
                                 VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, fill};
    UpdateDescriptorSets(d.handle, 1, &init, 0, NULL);
    VkDescriptorImageInfo mid = {VK_NULL_HANDLE, (VkImageView)(uintptr_t)33, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet mixed[] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 2, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &mid},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 5, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER}};
    UpdateDescriptorSets(d.handle, 2, mixed, 0, NULL);
    sparse_images(&d, set, 23, 4, 100, 1, 89);
    assert(d.stat_uds_joined == 22);
    for (unsigned i = 1; i < 89; i++) if (i % 4) {
        assert(H(observed[i].imageView) == (i == 2 ? 33 : 7));
        assert(observed[i].imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    sparse_images(&d, set, 23, 4, 100, 0, 0);
    assert(d.stat_uds_skipped == 23);

    VkSemaphoreTypeCreateInfo type = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    VkSemaphoreSubmitInfo sig = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .value = 1,
                                 .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
    assert(CreateSemaphore(d.handle, &sci, NULL, &sig.semaphore) == VK_SUCCESS);
    VkCommandBufferSubmitInfo cmd = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                                     .commandBuffer = (VkCommandBuffer)(uintptr_t)0x9844};
    VkSubmitInfo2 batch = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1,
                           .pCommandBufferInfos = &cmd, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &sig};
    assert(QueueSubmit2(q, 1, &batch, VK_NULL_HANDLE) == VK_SUCCESS);
    // The display's acquire/release commands signal only a binary semaphore.
    // They must neither flush unrelated writes nor erase a real reader on q.
    Command display = {.device = &d};
    VkCommandBufferSubmitInfo barrier = cmd;
    barrier.commandBuffer = (VkCommandBuffer)(uintptr_t)0x9866;
    VkSemaphoreSubmitInfo binary = sig;
    binary.value = 0;
    binary.semaphore = (VkSemaphore)(uintptr_t)0x9877;
    VkSubmitInfo2 present = batch;
    present.pCommandBufferInfos = &barrier;
    present.pSignalSemaphoreInfos = &binary;
    map_put(&commands, H(barrier.commandBuffer), &display);
    assert(BeginCommandBuffer(barrier.commandBuffer, NULL) == VK_SUCCESS);
    UpdateDescriptorSets(d.handle, 1, mixed, 0, NULL);
    assert(QueueSubmit2(other, 1, &present, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(QueueSubmit2(q, 1, &present, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(d.uds_count == 1 && d.stat_no_shader == 2 && !d.submitted[1].queue);
    assert(ResetDescriptorPool(d.handle, (VkDescriptorPool)(uintptr_t)0x9900, 0) == VK_SUCCESS);
    assert(d.uds_count == 1 && d.stat_pool_bypass == 1);
    assert(array_progress(&d) == UDS_IN_FLIGHT);
    flush_uds(&d);
    sparse_images(&d, set, 23, 4, 200, 23, 23);
    assert(counter_reads == 4 && d.stat_uds_busy == 1 && d.stat_uds_retries == 1);
    assert(d.stat_uds_extra_checks == 2 && !d.stat_uds_late_recovered);
    VkDescriptorImageInfo contiguous[] = {observed[4], observed[1], observed[2], observed[3], observed[0]};
    VkWriteDescriptorSet run = init;
    run.descriptorCount = 5;
    run.pImageInfo = contiguous;
    image_writes = image_slots = counter_reads = 0;
    UpdateDescriptorSets(d.handle, 1, &run, 0, NULL);
    flush_uds(&d);
    assert(image_writes == 1 && image_slots == 5 && !counter_reads);
    assert(d.stat_uds_skipped == 24 && d.stat_uds_joined == 22);
    complete_after_write = 1;
    sparse_images(&d, set, 23, 4, 250, 2, 86);
    assert(counter_reads == 2 && d.stat_uds_recovered == 1 && d.stat_uds_joined == 43);
    assert(observed[2].imageView == mid.imageView);
    completed = 0;
    complete_after_write = 1;
    complete_at_count = 4;
    sparse_images(&d, set, 23, 4, 4000, 5, 77);
    assert(counter_reads == 3 && d.stat_uds_late_recovered == 1);
    completed = 0;
    complete_after_write = 1;
    complete_at_count = 10;
    sparse_images(&d, set, 23, 4, 5000, 11, 59);
    assert(counter_reads == 4 && d.stat_uds_late_recovered == 2);
    assert(observed[2].imageView == mid.imageView);
    puts("Vulkan adapter: sparse tails recover after four and ten exact writes passed");
    counter_result = VK_ERROR_DEVICE_LOST;
    sparse_images(&d, set, 2, 4, 300, 2, 2);
    assert(d.stat_uds_unknown == 1);
    counter_result = VK_SUCCESS;
    assert(QueueSubmit2(q, 0, NULL, VK_NULL_HANDLE) == VK_SUCCESS);
    sparse_images(&d, set, 2, 4, 400, 1, 5);
    CmdExecuteCommands(barrier.commandBuffer, 1, &cmd.commandBuffer);
    assert(QueueSubmit2(other, 1, &present, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(array_progress(&d) == UDS_UNKNOWN);
    assert(BeginCommandBuffer(barrier.commandBuffer, NULL) == VK_SUCCESS);
    assert(display.no_shader);
    CmdBindPipeline(barrier.commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, (VkPipeline)(uintptr_t)1);
    assert(!display.no_shader);
    reset_state(&display);
    assert(!display.no_shader);
    map_take(&commands, H(barrier.commandBuffer));
    atomic_fetch_add(&command_epoch, 1);
    puts("Vulkan adapter: AHB barrier submissions, secondary readers and in-flight progress passed");
    sig.value = 2;
    assert(QueueSubmit2(other, 1, &batch, VK_NULL_HANDLE) == VK_SUCCESS);
    sparse_images(&d, set, 2, 4, 500, 2, 2);
    completed = 2;
    DestroyImageView(d.handle, mid.imageView, NULL);
    sparse_images(&d, set, 2, 4, 600, 2, 2);
    image_writes = 0;
    UpdateDescriptorSets(d.handle, 1, mixed, 0, NULL);
    flush_uds(&d);
    assert(image_writes == 1);  // Same numeric handle, new view.
    sparse_images(&d, set, 2, 4, 700, 1, 5);
    sparse_images(&d, set, 2, UDS_GAP + 2, 800, 1, UDS_GAP + 3);
    sparse_images(&d, set, 6, UDS_WIDE_GAP + 1, 810, 2, 6 + UDS_WIDE);
    assert(d.stat_wide_join == 5 && d.stat_wide_slots == UDS_WIDE + UDS_GAP + 1);
    completed = 1;
    sparse_images(&d, set, 6, UDS_WIDE_GAP + 1, 820, 6, 6);
    completed = 2;
    sparse_images(&d, set, 2, 65535, 900, 2, 2);
    sparse_images(&d, set, 11, UDS_GAP + 1, 1000, 1, 11 + 10 * UDS_GAP);

    // Compare with sequential updates, including overlapping writes, hash
    // collisions, repeated fallback views and a mixture of layouts.
    memcpy(fill, observed, sizeof observed);
    unsigned seed = 9;
    for (unsigned round = 0; round < 100; ++round) {
        for (unsigned i = 0; i < 80; ++i) {
            seed = seed * 1664525u + 1013904223u;
            unsigned idx = (seed >> 16) % 1024;
            VkDescriptorImageInfo x = {VK_NULL_HANDLE, (VkImageView)(uintptr_t)(7 + (seed >> 8) % 61),
                (seed & 1) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet w = init;
            w.dstArrayElement = idx;
            w.descriptorCount = 1;
            w.pImageInfo = &x;
            fill[idx] = x;
            UpdateDescriptorSets(d.handle, 1, &w, 0, NULL);
        }
        flush_uds(&d);
        for (unsigned i = 0; i < 1024; ++i) {
            assert(observed[i].imageView == fill[i].imageView);
            assert(observed[i].imageLayout == fill[i].imageLayout);
        }
    }
    DestroySemaphore(d.handle, sig.semaphore, NULL);
    assert(CreateSemaphore(d.handle, &sci, NULL, &sig.semaphore) == VK_SUCCESS);
    sparse_images(&d, set, 2, 4, 1100, 2, 2);
    assert(!counter_reads);
    sig.value = 3;
    submit_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    assert(QueueSubmit2(q, 1, &batch, VK_NULL_HANDLE) == submit_result);
    submit_result = VK_SUCCESS;
    assert(array_progress(&d) == UDS_UNKNOWN);
    VkCopyDescriptorSet copy = {VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, NULL, set, 0, 4, set, 0, 0, 1};
    UpdateDescriptorSets(d.handle, 0, NULL, 1, &copy);
    assert(!mirror_set(&d, set));
    sparse_images(&d, set, 2, 4, 1100, 2, 2);
    UpdateDescriptorSets(d.handle, 1, mixed, 0, NULL);
    assert(ResetDescriptorPool(d.handle, (VkDescriptorPool)(uintptr_t)0x9900, 0) == VK_SUCCESS);
    assert(!d.uds_count && d.stat_pool_bypass == 1);
    assert(ResetDescriptorPool(d.handle, ai.descriptorPool, 0) == VK_SUCCESS);
    assert(AllocateDescriptorSets(d.handle, &ai, &set) == VK_SUCCESS);
    UpdateDescriptorSets(d.handle, 1, &init, 0, NULL);
    assert(mirror_set(&d, set)->arrays[0]);
    d.CreateDescriptorUpdateTemplate = make_template;
    d.UpdateDescriptorSetWithTemplate = use_template;
    d.DestroyDescriptorUpdateTemplate = drop_template;
    d.DestroyDescriptorSetLayout = drop_layout;
    for (unsigned j = 0; j < UDS_SAMPLES; ++j) {
        record_uds_trial(&d.trials[0], 0, 2, 1000);
        record_uds_trial(&d.trials[0], 0, 2, j < 3 ? 20000 : 300);
        record_uds_trial(&d.trials[1], 1, 3, 1000);
        record_uds_trial(&d.trials[1], 1, 3, 950);
    }
    assert(d.trials[0].use_fast && !d.trials[1].use_fast);
    assert(array_progress(&d) == UDS_UNKNOWN);
    sparse_images(&d, set, 2, 65535, 2100, 2, 2);
    sparse_images(&d, set, 3, 500, 2200, 3, 3);
    sparse_images(&d, set, 8, 4, 2300, 8, 8);
    sparse_images(&d, set, 128, 4, 2400, 128, 128);
    sparse_images(&d, set, 129, 4, 2600, 129, 129);
    assert(made_templates == 2 && destroyed_templates == 2 && d.stat_template_writes == 130);
    assert(observed[1].imageView == fill[1].imageView);
    VkDescriptorImageInfo pair[] = {mid, fill[1]};
    VkWriteDescriptorSet parts[] = {init, init};
    for (unsigned j = 0; j < 2; ++j) {
        parts[j].dstArrayElement = 20 + 8 * j;
        parts[j].descriptorCount = 2;
        parts[j].pImageInfo = pair;
    }
    pair[1].imageView = (VkImageView)(uintptr_t)9000;
    UpdateDescriptorSets(d.handle, 2, parts, 0, NULL);
    flush_uds(&d);
    assert(made_templates == 3 && ranges[1].offset == 2 * sizeof *pair);
    assert(observed[29].imageView == pair[1].imageView && observed[20].imageView == mid.imageView);
    fail_template = 1;
    sparse_images(&d, set, 2, 4, 2800, 2, 2);
    assert(d.templates_off && made_templates == 3);
    d.templates_off = fail_template = 0;
    parallel_images(&d, init);
    DestroyDescriptorSetLayout(d.handle, layout, NULL);
    assert(!d.worker.started && !independent_uds(&d, 2, parts));
    sparse_images(&d, set, 2, 4, 2900, 2, 2);
    assert(made_templates == 3 && destroyed_templates == 3);
    UpdateDescriptorSets(d.handle, 1, mixed, 0, NULL);
    assert(d.uds_count == 1);
    puts("Vulkan adapter: sparse templates, timing selection, layout retirement and fallback passed");
    assert(ResetDescriptorPool(d.handle, ai.descriptorPool, 0) == VK_SUCCESS);
    assert(!mirror_set(&d, set) && !d.uds_count);
    DestroySemaphore(d.handle, sig.semaphore, NULL);
    map_take(&queues, H(other));
    map_take(&queues, H(q));
    map_take(&devices, H(d.handle));
    free(fill);
    free(d.uds_entries);
    free(d.uds_infos);
    free(d.uds_writes);
    pthread_mutex_destroy(&d.uds_lock);
    puts("Vulkan adapter: bindless image contents, queue progress, reuse and bounds passed");
}

static unsigned mock_pc_merges, mock_pc_get_calls;
static VkResult merge_result;
static int finish_during_merge;
static void* concurrent_cache_user(void* arg) {
    Device* d = arg;
    assert(!pthread_rwlock_tryrdlock(&d->pipe_cache_rwlock));
    assert(pthread_mutex_trylock(&d->pipe_export_lock) != 0);
    pthread_rwlock_unlock(&d->pipe_cache_rwlock);
    atomic_store_explicit(&d->pipe_cache_dirty, 1, memory_order_release);
    return NULL;
}
static VkPipelineCache mock_last_merge_dst, mock_last_merge_src;
static VkResult VKAPI_CALL mock_create_pc(VkDevice dev, const VkPipelineCacheCreateInfo* info,
                                          const VkAllocationCallbacks* alloc, VkPipelineCache* out) {
    (void)dev; (void)info; (void)alloc;
    *out = (VkPipelineCache)(uintptr_t)0x8100;
    return VK_SUCCESS;
}
static VkResult VKAPI_CALL mock_merge_pc(VkDevice dev, VkPipelineCache dst, uint32_t n,
                                         const VkPipelineCache* srcs) {
    assert(n == 1 && srcs != NULL);
    if (finish_during_merge) {
        Device* d = device_of(dev);
        assert(srcs[0] == d->pipe_cache && !d->pipe_cache_dirty);
        pthread_t thread;
        assert(!pthread_create(&thread, NULL, concurrent_cache_user, d));
        assert(!pthread_join(thread, NULL));
        finish_during_merge = 0;
    }
    mock_pc_merges++;
    mock_last_merge_dst = dst;
    mock_last_merge_src = srcs[0];
    return merge_result;
}
static VkResult VKAPI_CALL mock_get_pc_data(VkDevice dev, VkPipelineCache cache, size_t* size,
                                            void* data) {
    (void)dev; (void)cache; (void)data;
    mock_pc_get_calls++;
    if (size) *size = 16;
    return VK_SUCCESS;
}
static void VKAPI_CALL mock_destroy_pipe(VkDevice dev, VkPipeline p, const VkAllocationCallbacks* a) {
    (void)dev; (void)p; (void)a;
}

int main(void) {
    bindless_images();
    repeated_draws();
    submissions();
    puts("Vulkan adapter: repeated draws, state reset and submission batches passed");
    handle_reuse();
    concurrent_variants();
    puts("Vulkan adapter: reused handle and concurrent pipeline variants passed");
    renderings_one_at_a_time();
    calls = 0;
    puts("Vulkan adapter: a render pass's begins and ends one at a time passed");
    Device device = {.CmdPipelineBarrier = barriers, .UpdateDescriptorSets = writes};
    Command command = {.device = &device};
    VkCommandBuffer cb = (VkCommandBuffer)&command;
    map_put(&commands, H(cb), &command);
    VkImageMemoryBarrier2 images[20] = {0};
    for (unsigned i = 0; i < 20; i++) {
        images[i].image = (VkImage)(uintptr_t)(i + 1);
        images[i].srcStageMask = i == 17 || i == 18 ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                                  : i % 2 ? VK_PIPELINE_STAGE_2_BLIT_BIT : VK_PIPELINE_STAGE_2_COPY_BIT;
        images[i].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        images[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        images[i].newLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
        images[i].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    }
    VkDependencyInfo dep = {.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
                            .imageMemoryBarrierCount = 20, .pImageMemoryBarriers = images};
    CmdPipelineBarrier2(cb, &dep);
    assert(calls == 4 && seen == 20);

    VkDevice dev = (VkDevice)&device;
    map_put(&devices, H(dev), &device);
    ImageFacts depth = {.format = VK_FORMAT_D24_UNORM_S8_UINT};
    VkImageView view = (VkImageView)&depth;
    map_put(&views, H(view), &depth);
    VkDescriptorImageInfo infos[] = {{.imageLayout = VK_IMAGE_LAYOUT_GENERAL},
                                     {.imageView = view, .imageLayout = VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet w[18] = {0};
    original = w;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w[0].descriptorCount = 1;
    w[0].pImageInfo = (const VkDescriptorImageInfo*)(uintptr_t)1; // ignored for buffers
    for (unsigned i = 1; i < 18; i++) {
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w[i].descriptorCount = 2;
        w[i].pImageInfo = infos;
    }
    calls = 0;
    UpdateDescriptorSets(dev, 1, w, 0, NULL);
    UpdateDescriptorSets(dev, 2, w, 0, NULL);
    UpdateDescriptorSets(dev, 18, w, 0, NULL);
    assert(calls == 3 && infos[1].imageLayout == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL);
    VkWriteDescriptorSet mixed[65];
    for (unsigned i = 0; i < 65; i++) {
        mixed[i] = w[i == 31 || i >= 63 ? 1 : 0];
        mixed[i].dstBinding = i;
    }
    original = mixed;
    device.UpdateDescriptorSets = sparse_writes;
    UpdateDescriptorSets(dev, 64, mixed, 0, NULL);
    UpdateDescriptorSets(dev, 65, mixed, 0, NULL);
    assert(calls == 5 && infos[1].imageLayout == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL);
    puts("Vulkan adapter: 20 image barriers in 4 calls, descriptor updates passed");

    assert(!adaptable_api(VK_MAKE_API_VERSION(0, 1, 0, 68)));
    assert(adaptable_api(VK_API_VERSION_1_1));
    assert(adaptable_api(VK_MAKE_API_VERSION(0, 1, 1, 213)));
    assert(adaptable_api(VK_MAKE_API_VERSION(0, 1, 2, 198)));
    assert(!adaptable_api(VK_API_VERSION_1_3));
    assert(!adaptable_api(VK_MAKE_API_VERSION(0, 1, 4, 305)));
    assert(!adaptable_api(VK_MAKE_API_VERSION(1, 1, 1, 0)));
    puts("Vulkan adapter: API version filter passed");

    VkPhysicalDeviceProperties ok_mali = {.vendorID = 0x13B5, .driverVersion = 38u << 22};
    strcpy(ok_mali.deviceName, "Mali-G78");
    assert(verified_arm_int64_driver(&ok_mali) == 1);
    VkPhysicalDeviceProperties other_gpu = ok_mali;
    strcpy(other_gpu.deviceName, "Mali-G77");
    assert(verified_arm_int64_driver(&other_gpu) == 0);
    VkPhysicalDeviceProperties other_drv = ok_mali;
    other_drv.driverVersion = 32u << 22;
    assert(verified_arm_int64_driver(&other_drv) == 0);
    VkPhysicalDeviceProperties other_vendor = ok_mali;
    other_vendor.vendorID = 0x5143;
    assert(verified_arm_int64_driver(&other_vendor) == 0);
    puts("Vulkan adapter: verified ARM int64 driver filter passed");

    VkPhysicalDeviceProperties ok_maleoon = {.vendorID = 0x19e5, .driverVersion = 0xfc9172c4u};
    strcpy(ok_maleoon.deviceName, "Maleoon 920");
    assert(verified_maleoon_driver(&ok_maleoon) == 1);
    VkPhysicalDeviceProperties other_m_gpu = ok_maleoon;
    strcpy(other_m_gpu.deviceName, "Maleoon 910");
    assert(verified_maleoon_driver(&other_m_gpu) == 0);
    VkPhysicalDeviceProperties other_m_drv = ok_maleoon;
    other_m_drv.driverVersion = 0xfc9172c5u;
    assert(verified_maleoon_driver(&other_m_drv) == 0);
    VkPhysicalDeviceProperties other_m_vendor = ok_maleoon;
    other_m_vendor.vendorID = 0x13B5;
    assert(verified_maleoon_driver(&other_m_vendor) == 0);

    VkPhysicalDeviceProperties ok_m910 = {.vendorID = 0x19e5, .driverVersion = 0x761b408fu};
    strcpy(ok_m910.deviceName, "Maleoon 910");
    assert(verified_maleoon_910_driver(&ok_m910) == 1);
    assert(verified_maleoon_910_driver(&ok_maleoon) == 0);
    VkPhysicalDeviceProperties other_m910_drv = ok_m910;
    other_m910_drv.driverVersion = 0x761b4090u;
    assert(verified_maleoon_910_driver(&other_m910_drv) == 1);
    VkPhysicalDeviceProperties other_m910_vendor = ok_m910;
    other_m910_vendor.vendorID = 0x13B5;
    assert(verified_maleoon_910_driver(&other_m910_vendor) == 0);

    // Maleoon 910 BDA uvec2<->ptr and uvec2<->u64 OpBitcast lowering
    {
        const uint32_t bda_spv[] = {
            0x07230203u, 0x00010400u, 0, 20, 0,
            (2u << 16) | 17u, 1u,     // Shader
            (2u << 16) | 17u, 11u,    // Int64
            (2u << 16) | 17u, 5347u,  // PhysicalStorageBufferAddresses
            (3u << 16) | 14u, 5348u, 1u,
            (4u << 16) | 21u, 1u, 32u, 0u,  // %1 = u32
            (4u << 16) | 23u, 2u, 1u, 2u,   // %2 = uvec2
            (4u << 16) | 21u, 3u, 64u, 0u,  // %3 = u64
            (4u << 16) | 32u, 4u, 5349u, 1u,// %4 = ptr PSB u32
            (2u << 16) | 19u, 5u,           // %5 = void
            (3u << 16) | 33u, 6u, 5u,       // %6 = fn()
            (4u << 16) | 43u, 1u, 7u, 1u,   // %7 = u32 1
            (5u << 16) | 54u, 5u, 8u, 0u, 6u, // OpFunction
            (2u << 16) | 248u, 9u,          // OpLabel
            (5u << 16) | 80u, 2u, 10u, 7u, 7u, // %10 = uvec2(1,1)
            (4u << 16) | 124u, 3u, 11u, 10u,   // %11 = OpBitcast u64 %10
            (4u << 16) | 120u, 4u, 12u, 11u,   // %12 = OpConvertUToPtr %4 %11
            (4u << 16) | 117u, 3u, 13u, 12u,   // %13 = OpConvertPtrToU %3 %12
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
        size_t nw = 0;
        uint32_t* bda = lower_bda_uvec2_ptr(bda_spv, sizeof bda_spv / 4, &nw);
        assert(bda != NULL);
        int saw_utoptr = 0, saw_ptrtou = 0, saw_bitcast_ptr = 0;
        for (size_t i = 5; i < nw;) {
            uint32_t n = bda[i] >> 16, op = bda[i] & 0xffff;
            if (op == 120) saw_utoptr = 1;
            if (op == 117) saw_ptrtou = 1;
            if (op == 124 && bda[i + 1] == 4u && bda[i + 2] == 12u && bda[i + 3] == 10u)
                saw_bitcast_ptr = 1;
            i += n;
        }
        assert(!saw_utoptr && !saw_ptrtou && saw_bitcast_ptr);
        size_t nw2 = 0;
        uint32_t* bc = lower_bitcast_64_v2x32(bda, nw, &nw2);
        assert(bc != NULL);
        int saw_u64_bitcast = 0;
        for (size_t i = 5; i < nw2;) {
            uint32_t n = bc[i] >> 16, op = bc[i] & 0xffff;
            if (op == 124 && bc[i + 1] == 3u && bc[i + 2] == 11u) saw_u64_bitcast = 1;
            i += n;
        }
        assert(!saw_u64_bitcast);
        free(bc);
        free(bda);
    }
    puts("Vulkan adapter: Maleoon 910 filter, BDA uvec2<->ptr and u64 bitcast lowering passed");

    // Maleoon SPIR-V *ArrayDynamicIndexing capability strip: removes caps 28..31 only in the
    // capability section, preserves other caps and module body, and returns NULL when unneeded.
    {
        const uint32_t clean_spv[] = {
            0x07230203u, 0x00010500u, 0, 10, 0,
            (2u << 16) | 17u, 1u,   // OpCapability Shader
            (2u << 16) | 17u, 11u,  // OpCapability Int64
            (3u << 16) | 14u, 0u, 1u, // OpMemoryModel Logical GLSL450
        };
        size_t out_n = 0;
        assert(strip_dyn_index_caps_spirv(clean_spv, sizeof clean_spv / 4, &out_n) == NULL);

        const uint32_t dirty_spv[] = {
            0x07230203u, 0x00010500u, 0, 10, 0,
            (2u << 16) | 17u, 1u,   // OpCapability Shader (keep)
            (2u << 16) | 17u, 28u,  // UniformBufferArrayDynamicIndexing (strip)
            (2u << 16) | 17u, 29u,  // SampledImageArrayDynamicIndexing (strip)
            (2u << 16) | 17u, 11u,  // Int64 (keep)
            (2u << 16) | 17u, 30u,  // StorageBufferArrayDynamicIndexing (strip)
            (2u << 16) | 17u, 31u,  // StorageImageArrayDynamicIndexing (strip)
            (3u << 16) | 14u, 0u, 1u, // OpMemoryModel
            // Body word that happens to look like OpCapability 28 must stay untouched.
            (2u << 16) | 17u, 28u,
        };
        uint32_t* stripped = strip_dyn_index_caps_spirv(dirty_spv, sizeof dirty_spv / 4, &out_n);
        assert(stripped != NULL);
        assert(out_n == sizeof dirty_spv / 4 - 8);
        assert(stripped[5] == ((2u << 16) | 17u) && stripped[6] == 1u);
        assert(stripped[7] == ((2u << 16) | 17u) && stripped[8] == 11u);
        assert(stripped[9] == ((3u << 16) | 14u));
        assert(stripped[12] == ((2u << 16) | 17u) && stripped[13] == 28u);
        free(stripped);
    }
    puts("Vulkan adapter: Maleoon 920 driver filter and SPIR-V cap strip passed");

    // Maleoon NoPerspective InterpolateAtOffset lowering: the op becomes the input as loaded
    // plus its derivatives times (pixel centre - FragCoord + offset), with a FragCoord input
    // declared, decorated and listed in the fragment interface; the module's own vec2, vec4 and
    // result id are kept. An input without NoPerspective is left alone.
    {
#define I(n, op) ((uint32_t)(n) << 16 | (op))
        // %1 GLSL.std.450, %2 main, %3 v (NoPerspective input), %4 o, %5 void, %6 fn, %7 float,
        // %8 vec4, %9 vec2, %10 *Input vec4, %11 *Output vec4, %12 0.0, %13 vec2(0), %14 label,
        // %15 the interpolated value.
        uint32_t module[] = {
            0x07230203u, 0x00010000u, 0, 16, 0,
            I(2, 17), 1,                                           // OpCapability Shader
            I(2, 17), 52,                                          // OpCapability InterpolationFunction
            I(6, 11), 1, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0, // %1 = OpExtInstImport "GLSL.std.450"
            I(3, 14), 0, 1,                                        // OpMemoryModel Logical GLSL450
            I(7, 15), 4, 2, 0x6E69616Du, 0, 3, 4,                  // OpEntryPoint Fragment %2 "main" %3 %4
            I(3, 16), 2, 7,                                        // OpExecutionMode %2 OriginUpperLeft
            I(4, 71), 3, 30, 0,                                    // OpDecorate %3 Location 0
            I(3, 71), 3, 13,                                       // OpDecorate %3 NoPerspective
            I(4, 71), 4, 30, 0,                                    // OpDecorate %4 Location 0
            I(2, 19), 5,                                           // %5 = OpTypeVoid
            I(3, 33), 6, 5,                                        // %6 = OpTypeFunction %5
            I(3, 22), 7, 32,                                       // %7 = OpTypeFloat 32
            I(4, 23), 8, 7, 4,                                     // %8 = OpTypeVector %7 4
            I(4, 23), 9, 7, 2,                                     // %9 = OpTypeVector %7 2
            I(4, 32), 10, 1, 8,                                    // %10 = OpTypePointer Input %8
            I(4, 32), 11, 3, 8,                                    // %11 = OpTypePointer Output %8
            I(4, 59), 10, 3, 1,                                    // %3 = OpVariable %10 Input
            I(4, 59), 11, 4, 3,                                    // %4 = OpVariable %11 Output
            I(4, 43), 7, 12, 0,                                    // %12 = OpConstant %7 0.0
            I(5, 44), 9, 13, 12, 12,                               // %13 = OpConstantComposite %9 %12 %12
            I(5, 54), 5, 2, 0, 6,                                  // %2 = OpFunction %5 None %6
            I(2, 248), 14,                                         // %14 = OpLabel
            I(7, 12), 8, 15, 1, 78, 3, 13,                         // %15 = OpExtInst %8 %1 InterpolateAtOffset %3 %13
            I(3, 62), 4, 15,                                       // OpStore %4 %15
            I(1, 253),                                             // OpReturn
            I(1, 56),                                              // OpFunctionEnd
        };
        const size_t words = sizeof module / 4;
        size_t out_n = 0;
        uint32_t* lowered = lower_np_interpolate_at_offset(module, words, &out_n);
        assert(lowered && out_n > words);
        assert(lowered[0] == module[0] && lowered[3] > module[3]);
        uint32_t frag_coord = 0, new_vectors = 0, dpdx = 0, dpdy = 0, fract = 0, interface_has = 0;
        uint32_t defines_result = 0, offsets_used = 0, loads_v = 0;
        size_t i = 5;
        for (; i < out_n; i += lowered[i] >> 16) {
            const uint32_t* w = lowered + i;
            uint32_t n = w[0] >> 16, op = w[0] & 0xffff;
            assert(n && i + n <= out_n);
            if (op == 71 && n == 4 && w[2] == 11 && w[3] == 15) frag_coord = w[1];
            if (op == 23) new_vectors++;
            if (op == 12) {
                assert(w[4] != 78);  // no InterpolateAtOffset left
                fract += w[4] == 10;
            }
            dpdx += op == 207;
            dpdy += op == 208;
            if (op == 129 && w[2] == 15) defines_result = w[1] == 8;
            if (op == 129) offsets_used += w[3] == 13 || w[4] == 13;
            if (op == 61 && w[3] == 3) loads_v = w[1] == 8;
        }
        assert(i == out_n);
        assert(frag_coord >= 16 && frag_coord < lowered[3]);
        for (i = 5; i < out_n; i += lowered[i] >> 16)
            if ((lowered[i] & 0xffff) == 15)
                for (uint32_t k = 5; k < (lowered[i] >> 16); k++) interface_has |= lowered[i + k] == frag_coord;
        assert(interface_has);
        assert(new_vectors == 2);  // the module's own vec4 and vec2, none added
        assert(dpdx == 1 && dpdy == 1 && fract == 1 && defines_result && offsets_used == 1 && loads_v);
        free(lowered);

        // Without NoPerspective the driver's own InterpolateAtOffset stays.
        uint32_t smooth[sizeof module / 4];
        memcpy(smooth, module, sizeof module);
        for (i = 5; i < words; i += smooth[i] >> 16)
            if (smooth[i] == I(3, 71) && smooth[i + 2] == 13) smooth[i + 2] = 0 /* RelaxedPrecision */;
        assert(lower_np_interpolate_at_offset(smooth, words, &out_n) == NULL);

        // Centroid or Sample as well: loaded elsewhere than FragCoord says, also left alone.
        // (The output's Location decoration, four words, becomes the input's decoration and
        // an OpNop.)
        for (uint32_t dec = 16; dec <= 17; ++dec) {
            uint32_t elsewhere[sizeof module / 4];
            memcpy(elsewhere, module, sizeof module);
            for (i = 5; i < words; i += elsewhere[i] >> 16)
                if (elsewhere[i] == I(4, 71) && elsewhere[i + 1] == 4) {
                    elsewhere[i] = I(3, 71);
                    elsewhere[i + 1] = 3;
                    elsewhere[i + 2] = dec;
                    elsewhere[i + 3] = I(1, 0);
                    break;
                }
            assert(lower_np_interpolate_at_offset(elsewhere, words, &out_n) == NULL);
        }
#undef I
    }
    puts("Vulkan adapter: Maleoon 920 NoPerspective InterpolateAtOffset lowering passed");

    // Deferred pipeline compilation failure: suppress draws and propagate via EndCommandBuffer.
    {
        Device fdev = {
            .CreateGraphicsPipelines = fail_compile,
            .CmdBindPipeline = rec_bind,
            .CmdDraw = rec_draw,
            .EndCommandBuffer = ok_end,
        };
        VkPipelineRasterizationStateCreateInfo raster = {0};
        Pipe fpipe = {.magic = PIPE_MAGIC, .device = &fdev, .dynamic = D_CULL, .lock = PTHREAD_MUTEX_INITIALIZER};
        fpipe.info.pRasterizationState = &raster;
        map_put(&pipes, H(&fpipe), &fpipe);
        Command* fcmd = calloc(1, sizeof *fcmd);
        fcmd->device = &fdev;
        VkCommandBuffer fcb = (VkCommandBuffer)fcmd;
        map_put(&commands, H(fcb), fcmd);
        // Case 1: initial variant compilation fails -> 0 draws, EndCommandBuffer returns error.
        fail_mode = 1;
        draws_seen = binds_seen = 0;
        reset_state(fcmd);
        CmdBindPipeline(fcb, VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)(uintptr_t)&fpipe);
        CmdDraw(fcb, 3, 1, 0, 0);
        assert(draws_seen == 0 && binds_seen == 0);
        assert(EndCommandBuffer(fcb) != VK_SUCCESS);
        // Case 2: first variant succeeds, second fails -> only 1 draw, EndCommandBuffer returns error.
        fail_mode = 2;
        draws_seen = binds_seen = 0;
        reset_state(fcmd);
        CmdBindPipeline(fcb, VK_PIPELINE_BIND_POINT_GRAPHICS, (VkPipeline)(uintptr_t)&fpipe);
        CmdDraw(fcb, 3, 1, 0, 0);
        assert(draws_seen == 1 && binds_seen == 1);
        CmdSetCullMode(fcb, VK_CULL_MODE_BACK_BIT);
        CmdDraw(fcb, 3, 1, 0, 0);
        assert(draws_seen == 1 && binds_seen == 1);
        assert(EndCommandBuffer(fcb) != VK_SUCCESS);
        for (Variant* v = fpipe.variants; v;) {
            Variant* next = v->next;
            free(v);
            v = next;
        }
        map_take(&pipes, H(&fpipe));
        forget_command(fcb);
        puts("Vulkan adapter: deferred pipeline failure suppression passed");
    }

    // Workgroup zero-initialization: preserve when native, emit OpStore + OpControlBarrier when emulated.
    {
        const uint32_t mod[] = {
            0x07230203u, 0x00010500u, 0u, 20u, 0u,
            (2u << 16) | 17u, 1u,                       // OpCapability Shader
            (5u << 16) | 15u, 5u, 10u, 0x6e69616du, 0u, // OpEntryPoint GLCompute %10 "main"
            (4u << 16) | 21u, 1u, 32u, 0u,              // OpTypeInt %1 32 0
            (3u << 16) | 46u, 1u, 2u,                   // OpConstantNull %1 %2
            (4u << 16) | 32u, 3u, 4u, 1u,               // OpTypePointer %3 Workgroup %1
            (5u << 16) | 59u, 3u, 4u, 4u, 2u,           // OpVariable %3 %4 Workgroup %2
            (2u << 16) | 19u, 5u,                       // OpTypeVoid %5
            (3u << 16) | 33u, 6u, 5u,                   // OpTypeFunction %6 %5
            (4u << 16) | 32u, 7u, 7u, 1u,               // OpTypePointer %7 Function %1
            (5u << 16) | 54u, 5u, 10u, 0u, 6u,          // OpFunction %5 %10 None %6
            (2u << 16) | 248u, 11u,                     // OpLabel %11
            (4u << 16) | 59u, 7u, 12u, 7u,              // OpVariable %7 %12 Function
            (1u << 16) | 253u,                          // OpReturn
            (1u << 16) | 56u,                           // OpFunctionEnd
        };
        size_t nw = 0;
        uint32_t* kept = rewrite_spirv(mod, sizeof mod / 4, &nw, 1);
        assert(kept != NULL);
        int found_init_var = 0;
        for (size_t i = 5; i < nw; i += kept[i] >> 16)
            if ((kept[i] & 0xffff) == 59 && (kept[i] >> 16) == 5 && kept[i + 2] == 4 && kept[i + 4] == 2)
                found_init_var = 1;
        assert(found_init_var);
        free(kept);

        uint32_t* emu = rewrite_spirv(mod, sizeof mod / 4, &nw, 0);
        assert(emu != NULL);
        int stripped_var = 0, saw_fn_var = 0, saw_branch_cond = 0, saw_store = 0, saw_barrier = 0;
        for (size_t i = 5; i < nw; i += emu[i] >> 16) {
            uint32_t op = emu[i] & 0xffff, len = emu[i] >> 16;
            if (op == 59 && emu[i + 2] == 4) {
                assert(len == 4);
                stripped_var = 1;
            } else if (op == 59 && emu[i + 2] == 12) {
                assert(!saw_branch_cond && !saw_store && !saw_barrier);
                saw_fn_var = 1;
            } else if (op == 250) {
                assert(saw_fn_var && !saw_store);
                saw_branch_cond = 1;
            } else if (op == 62 && emu[i + 1] == 4 && emu[i + 2] == 2) {
                assert(saw_branch_cond && !saw_barrier);
                saw_store = 1;
            } else if (op == 224) {
                assert(saw_store);
                saw_barrier = 1;
            }
        }
        assert(stripped_var && saw_fn_var && saw_branch_cond && saw_store && saw_barrier);
        free(emu);
        puts("Vulkan adapter: workgroup zero-initialization rewrite passed");
    }

    // GetInstanceProcAddr discovers physical devices lazily so early lookups before
    // EnumeratePhysicalDevices still adapt Vulkan 1.1/1.2 while passing Vulkan 1.3 through.
    {
        setenv("IDROID_VULKAN_ADAPT", "1", 1);
        PFN_vkGetInstanceProcAddr saved_gipa = next_gipa;
        next_gipa = stub_gipa;

        stub_pd_api = VK_API_VERSION_1_3;
        Instance* unadapted = calloc(1, sizeof *unadapted);
        unadapted->handle = (VkInstance)(uintptr_t)0x3001;
        unadapted->gipa = stub_gipa;
        unadapted->has_adapted = -1;
        unadapted->EnumeratePhysicalDevices = stub_enum_pd;
        unadapted->GetPhysicalDeviceProperties = stub_pd_props;
        unadapted->EnumerateDeviceExtensionProperties = stub_enum_dev_exts;
        map_put(&instances, H(unadapted->handle), unadapted);
        assert(GetInstanceProcAddr(unadapted->handle, "vkQueueSubmit2") == dummy_next_fn);
        assert(__atomic_load_n(&unadapted->has_adapted, __ATOMIC_RELAXED) == 0);

        stub_pd_api = VK_API_VERSION_1_2;
        Instance* adapted_in = calloc(1, sizeof *adapted_in);
        adapted_in->handle = (VkInstance)(uintptr_t)0x3002;
        adapted_in->gipa = stub_gipa;
        adapted_in->has_adapted = -1;
        adapted_in->EnumeratePhysicalDevices = stub_enum_pd;
        adapted_in->GetPhysicalDeviceProperties = stub_pd_props;
        adapted_in->EnumerateDeviceExtensionProperties = stub_enum_dev_exts;
        map_put(&instances, H(adapted_in->handle), adapted_in);
        assert(GetInstanceProcAddr(adapted_in->handle, "vkQueueSubmit2") ==
               (PFN_vkVoidFunction)QueueSubmit2);
        assert(__atomic_load_n(&adapted_in->has_adapted, __ATOMIC_RELAXED) == 1);

        // Failed or incomplete discovery must not cache 0 or expose an unsafe wrapper.
        stub_enum_result = VK_INCOMPLETE;
        Instance* failed_probe = calloc(1, sizeof *failed_probe);
        failed_probe->handle = (VkInstance)(uintptr_t)0x3003;
        failed_probe->gipa = stub_gipa;
        failed_probe->has_adapted = -1;
        failed_probe->EnumeratePhysicalDevices = stub_enum_pd;
        failed_probe->GetPhysicalDeviceProperties = stub_pd_props;
        map_put(&instances, H(failed_probe->handle), failed_probe);
        assert(GetInstanceProcAddr(failed_probe->handle, "vkQueueSubmit2") == NULL);
        assert(__atomic_load_n(&failed_probe->has_adapted, __ATOMIC_RELAXED) == -1);
        stub_enum_result = VK_SUCCESS;

        // Device-list VK_INCOMPLETE retries and recovers without caching a stale failure.
        stub_incomplete_list_once = 1;
        stub_pd_api = VK_API_VERSION_1_3;
        assert(GetInstanceProcAddr(failed_probe->handle, "vkQueueSubmit2") == dummy_next_fn);
        assert(__atomic_load_n(&failed_probe->has_adapted, __ATOMIC_RELAXED) == 0);

        // Maleoon 920 (Vulkan 1.3): both instance-level and device-level vkCreateShaderModule
        // lookups receive the device-aware wrapper, while unrelated 1.3 functions and unaffected
        // 1.3 devices pass straight through to the driver.
        stub_pd_api = VK_API_VERSION_1_3;
        stub_pd_vendor = 0x19e5;
        stub_pd_driver = 0xfc9172c4u;
        stub_pd_name = "Maleoon 920";
        Instance* maleoon_in = calloc(1, sizeof *maleoon_in);
        maleoon_in->handle = (VkInstance)(uintptr_t)0x3004;
        maleoon_in->gipa = stub_gipa;
        maleoon_in->has_adapted = -1;
        maleoon_in->EnumeratePhysicalDevices = stub_enum_pd;
        maleoon_in->GetPhysicalDeviceProperties = stub_pd_props;
        maleoon_in->EnumerateDeviceExtensionProperties = stub_enum_dev_exts;
        map_put(&instances, H(maleoon_in->handle), maleoon_in);
        assert(GetInstanceProcAddr(maleoon_in->handle, "vkCreateShaderModule") ==
               (PFN_vkVoidFunction)CreateShaderModule);
        assert(GetInstanceProcAddr(maleoon_in->handle, "vkQueueSubmit2") == dummy_next_fn);
        assert(__atomic_load_n(&maleoon_in->has_adapted, __ATOMIC_RELAXED) == 0);
        assert(__atomic_load_n(&maleoon_in->has_maleoon_caps, __ATOMIC_RELAXED) == 1);

        // Unaffected Vulkan 1.3 instance must pass vkCreateShaderModule straight through.
        assert(GetInstanceProcAddr(unadapted->handle, "vkCreateShaderModule") == dummy_next_fn);

        // Device-level lookup matches on Maleoon 920 and passes through on unaffected 1.3 devices.
        Physical maleoon_phys = {.instance = maleoon_in, .adapted = 0, .strip_dyn_index_caps = 1};
        Device maleoon_dev = {.handle = (VkDevice)(uintptr_t)0x4001, .physical = &maleoon_phys, .gdpa = stub_gdpa};
        Physical other_phys = {.instance = unadapted, .adapted = 0, .strip_dyn_index_caps = 0};
        Device other_dev = {.handle = (VkDevice)(uintptr_t)0x4002, .physical = &other_phys, .gdpa = stub_gdpa};
        map_put(&devices, H(maleoon_dev.handle), &maleoon_dev);
        map_put(&devices, H(other_dev.handle), &other_dev);
        assert(GetDeviceProcAddr(maleoon_dev.handle, "vkCreateShaderModule") ==
               (PFN_vkVoidFunction)CreateShaderModule);
        assert(GetDeviceProcAddr(other_dev.handle, "vkCreateShaderModule") == dummy_next_fn);
        map_take(&devices, H(maleoon_dev.handle));
        map_take(&devices, H(other_dev.handle));
        map_take(&instances, H(maleoon_in->handle));
        free(maleoon_in);
        stub_pd_vendor = 0;
        stub_pd_driver = 0;
        stub_pd_name = NULL;

        map_take(&instances, H(failed_probe->handle));
        free(failed_probe);
        map_take(&instances, H(unadapted->handle));
        map_take(&instances, H(adapted_in->handle));
        free(unadapted);
        free(adapted_in);
        next_gipa = saved_gipa;
        puts("Vulkan adapter: GetInstanceProcAddr device wrapper gating passed");
    }

    // Coalescing deferred image/sampler descriptor updates: dedup latest seq, merge contiguous runs,
    // split across gaps and different (set, binding, type).
    {
        VkDescriptorSet s1 = (VkDescriptorSet)(uintptr_t)0x1001;
        VkDescriptorSet s2 = (VkDescriptorSet)(uintptr_t)0x1002;
        VkImageView v10_old = (VkImageView)(uintptr_t)0x2001;
        VkImageView v10_new = (VkImageView)(uintptr_t)0x2002;
        VkImageView v11 = (VkImageView)(uintptr_t)0x2003;
        VkImageView v12 = (VkImageView)(uintptr_t)0x2004;
        VkImageView v20 = (VkImageView)(uintptr_t)0x2005;
        VkImageView v_b1 = (VkImageView)(uintptr_t)0x2006;
        VkImageView v_s2 = (VkImageView)(uintptr_t)0x2007;

        PendingUds entries[7] = {
            {s1, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 12, 1, {VK_NULL_HANDLE, v12, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
            {s1, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 10, 2, {VK_NULL_HANDLE, v10_old, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
            {s1, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 11, 3, {VK_NULL_HANDLE, v11, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
            {s1, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 10, 4, {VK_NULL_HANDLE, v10_new, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
            {s1, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 20, 5, {VK_NULL_HANDLE, v20, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
            {s1, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 10, 6, {VK_NULL_HANDLE, v_b1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
            {s2, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 10, 7, {VK_NULL_HANDLE, v_s2, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}},
        };
        VkDescriptorImageInfo infos[7];
        VkWriteDescriptorSet writes[7];
        Device plain = {0};
        uint32_t nw = coalesce_pending_uds(&plain, entries, 7, infos, 7, writes);
        assert(nw == 4);
        assert(writes[0].dstSet == s1 && writes[0].dstBinding == 0 &&
               writes[0].dstArrayElement == 10 && writes[0].descriptorCount == 3);
        assert(writes[0].pImageInfo[0].imageView == v10_new);
        assert(writes[0].pImageInfo[1].imageView == v11);
        assert(writes[0].pImageInfo[2].imageView == v12);
        assert(writes[1].dstSet == s1 && writes[1].dstBinding == 0 &&
               writes[1].dstArrayElement == 20 && writes[1].descriptorCount == 1 &&
               writes[1].pImageInfo[0].imageView == v20);
        assert(writes[2].dstSet == s1 && writes[2].dstBinding == 1 &&
               writes[2].dstArrayElement == 10 && writes[2].descriptorCount == 1 &&
               writes[2].pImageInfo[0].imageView == v_b1);
        assert(writes[3].dstSet == s2 && writes[3].dstBinding == 0 &&
               writes[3].dstArrayElement == 10 && writes[3].descriptorCount == 1 &&
               writes[3].pImageInfo[0].imageView == v_s2);
        puts("Vulkan adapter: descriptor update coalescing passed");
    }

    // Concurrent flush synchronization: a second thread calling QueueSubmit2 while another
    // thread is inside the driver's UpdateDescriptorSets must wait until the flush completes.
    {
        Device conc_dev = {0};
        conc_dev.handle = (VkDevice)(uintptr_t)0x5001;
        conc_dev.coalesce_uds = 1;
        pthread_mutex_init(&conc_dev.uds_lock, NULL);
        atomic_init(&conc_dev.uds_pending, 0);
        conc_dev.UpdateDescriptorSets = mock_blocking_uds;
        conc_dev.QueueSubmit = mock_conc_submit;
        VkQueue conc_q = (VkQueue)(uintptr_t)0x5002;
        map_put(&devices, H(conc_dev.handle), &conc_dev);
        map_put(&queues, H(conc_q), &conc_dev);

        atomic_store(&uds_conc_entered, 0);
        atomic_store(&uds_conc_release, 0);
        atomic_store(&uds_conc_finished, 0);
        atomic_store(&uds_conc_submits, 0);

        VkDescriptorImageInfo ii = {VK_NULL_HANDLE, (VkImageView)(uintptr_t)0x5003,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                  NULL,
                                  (VkDescriptorSet)(uintptr_t)0x5004,
                                  0,
                                  0,
                                  1,
                                  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                  &ii,
                                  NULL,
                                  NULL};
        UpdateDescriptorSets(conc_dev.handle, 1, &w, 0, NULL);
        assert(atomic_load(&conc_dev.uds_pending) == 1);

        pthread_t t1, t2;
        assert(pthread_create(&t1, NULL, conc_submit_worker, conc_q) == 0);
        while (!atomic_load_explicit(&uds_conc_entered, memory_order_acquire))
            nanosleep(&(struct timespec){0, 1000000}, NULL);
        assert(pthread_create(&t2, NULL, conc_submit_worker, conc_q) == 0);
        nanosleep(&(struct timespec){0, 20000000}, NULL);
        assert(atomic_load_explicit(&uds_conc_submits, memory_order_acquire) == 0);
        atomic_store_explicit(&uds_conc_release, 1, memory_order_release);
        assert(pthread_join(t1, NULL) == 0);
        assert(pthread_join(t2, NULL) == 0);
        assert(atomic_load_explicit(&uds_conc_finished, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&uds_conc_submits, memory_order_acquire) == 2);
        assert(atomic_load_explicit(&conc_dev.uds_pending, memory_order_acquire) == 0);

        map_take(&queues, H(conc_q));
        map_take(&devices, H(conc_dev.handle));
        free(conc_dev.uds_entries);
        free(conc_dev.uds_infos);
        free(conc_dev.uds_writes);
        pthread_mutex_destroy(&conc_dev.uds_lock);
        puts("Vulkan adapter: concurrent descriptor flush synchronization passed");
    }

    // Emulated pipelineCreationCacheControl: guarded requests (FAIL_ON_PIPELINE_COMPILE_REQUIRED)
    // must conservatively return VK_PIPELINE_COMPILE_REQUIRED with VK_NULL_HANDLE and never invoke
    // the driver compiler, while unguarded requests still compile normally.
    {
        Physical guard_phys = {.adapted = 1, .emulate_cache_ctrl = 1};
        Device guard_dev = {0};
        guard_dev.handle = (VkDevice)(uintptr_t)0x6001;
        guard_dev.physical = &guard_phys;
        guard_dev.CreateComputePipelines = mock_create_compute_pipes;
        guard_dev.CreateGraphicsPipelines = mock_create_gfx_pipes;
        map_put(&devices, H(guard_dev.handle), &guard_dev);

        mock_compute_pipe_calls = 0;
        VkComputePipelineCreateInfo c_guarded = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pName = "main"},
        };
        VkPipeline cp = (VkPipeline)(uintptr_t)0xdead;
        assert(CreateComputePipelines(guard_dev.handle, VK_NULL_HANDLE, 1, &c_guarded, NULL, &cp) ==
               VK_PIPELINE_COMPILE_REQUIRED);
        assert(cp == VK_NULL_HANDLE);
        assert(mock_compute_pipe_calls == 0);

        // Mixed batch: guarded entry returns null, unguarded entry compiles once.
        VkComputePipelineCreateInfo c_batch[2] = {
            c_guarded,
            {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
             .flags = 0,
             .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pName = "main"}},
        };
        VkPipeline cp2[2] = {(VkPipeline)(uintptr_t)0xdead, (VkPipeline)(uintptr_t)0xbeef};
        assert(CreateComputePipelines(guard_dev.handle, VK_NULL_HANDLE, 2, c_batch, NULL, cp2) ==
               VK_PIPELINE_COMPILE_REQUIRED);
        assert(cp2[0] == VK_NULL_HANDLE && cp2[1] != VK_NULL_HANDLE);
        assert(mock_compute_pipe_calls == 1);

        // Guarded graphics pipeline request also returns VK_PIPELINE_COMPILE_REQUIRED without compiling.
        mock_gfx_pipe_calls = 0;
        VkGraphicsPipelineCreateInfo g_guarded = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
        };
        VkPipeline gp = (VkPipeline)(uintptr_t)0xdead;
        assert(CreateGraphicsPipelines(guard_dev.handle, VK_NULL_HANDLE, 1, &g_guarded, NULL, &gp) ==
               VK_PIPELINE_COMPILE_REQUIRED);
        assert(gp == VK_NULL_HANDLE);
        assert(mock_gfx_pipe_calls == 0);

        map_take(&devices, H(guard_dev.handle));
        puts("Vulkan adapter: compile-required pipeline guard passed");
    }

    // Maleoon 910 PhysicalStorageBuffer OpAccessChain collapsing.
    {
#define I(n, op) ((uint32_t)(n) << 16 | (op))
        const uint32_t mod[] = {
            0x07230203u, 0x00010400u, 0, 20, 0,
            I(2, 17), 1,                     // OpCapability Shader
            I(3, 14), 5348, 1,               // OpMemoryModel PhysicalStorageBuffer64 GLSL450
            I(4, 21), 1, 32, 0,              // %1 = uint
            I(4, 30), 2, 1, 1,               // %2 = struct { uint, uint }
            I(3, 30), 3, 2,                  // %3 = struct { %2 }
            I(4, 32), 4, 5349, 3,            // %4 = PSB* %3
            I(4, 32), 5, 5349, 2,            // %5 = PSB* %2
            I(4, 32), 6, 5349, 1,            // %6 = PSB* uint
            I(4, 43), 1, 7, 0,               // %7 = uint 0
            I(4, 43), 1, 8, 1,               // %8 = uint 1
            I(2, 19), 9,                     // %9 = void
            I(3, 33), 10, 9,                 // %10 = fn()
            I(5, 54), 9, 11, 0, 10,          // %11 = OpFunction
            I(2, 248), 12,                   // %12 = OpLabel
            I(4, 125), 4, 13, 7,             // %13 = OpConvertUToPtr %4 %7 (synthetic base)
            I(5, 65), 5, 14, 13, 7,          // %14 = OpAccessChain %5 %13 %7 (dead once collapsed)
            I(5, 65), 6, 15, 14, 8,          // %15 = OpAccessChain %6 %14 %8
            I(4, 61), 1, 16, 15,             // %16 = OpLoad %1 %15
            I(1, 253),                       // OpReturn
            I(1, 56),                        // OpFunctionEnd
        };
        const size_t words = sizeof mod / 4;
        size_t out_n = 0;
        uint32_t* out = collapse_psb_access_chains(mod, words, &out_n);
        assert(out != NULL && out_n == words - 4);
        int saw_14 = 0, saw_15 = 0;
        for (size_t i = 5; i < out_n; i += out[i] >> 16) {
            const uint32_t* w = out + i;
            uint32_t n = w[0] >> 16, op = w[0] & 0xffff;
            if (op == 65 && w[2] == 14) saw_14 = 1;
            if (op == 65 && w[2] == 15) {
                saw_15 = 1;
                assert(n == 6 && w[1] == 6 && w[3] == 13 && w[4] == 7 && w[5] == 8);
            }
        }
        assert(!saw_14 && saw_15);
        assert(collapse_psb_access_chains(out, out_n, &out_n) == NULL);
        free(out);
#undef I
    }
    puts("Vulkan adapter: Maleoon 910 PSB OpAccessChain collapsing passed");

    // Maleoon 910 OpBitcast %v4half %v2uint -> OpFConvert %v4float lowering to UnpackHalf2x16.
    {
#define I(n, op) ((uint32_t)(n) << 16 | (op))
        const uint32_t mod[] = {
            0x07230203u, 0x00010400u, 0, 20, 0,
            I(2, 17), 1,                     // OpCapability Shader
            I(2, 17), 9,                     // OpCapability Float16
            I(3, 14), 0, 1,                  // OpMemoryModel Logical GLSL450 (no GLSL.std.450 import)
            I(3, 71), 16, 29,                // OpDecorate %16 NoContraction
            I(4, 21), 1, 32, 0,              // %1 = uint
            I(4, 23), 2, 1, 2,               // %2 = v2uint
            I(3, 22), 3, 16,                 // %3 = half
            I(4, 23), 4, 3, 4,               // %4 = v4half
            I(3, 22), 5, 32,                 // %5 = float
            I(4, 23), 6, 5, 4,               // %6 = v4float (no v2float)
            I(4, 43), 1, 7, 0,               // %7 = uint 0
            I(2, 19), 9,                     // %9 = void
            I(3, 33), 10, 9,                 // %10 = fn()
            I(5, 54), 9, 11, 0, 10,          // %11 = OpFunction
            I(2, 248), 12,                   // %12 = OpLabel
            I(5, 80), 2, 14, 7, 7,           // %14 = OpCompositeConstruct %2 %7 %7
            I(4, 124), 4, 15, 14,            // %15 = OpBitcast %4 %14
            I(4, 115), 6, 16, 15,            // %16 = OpFConvert %6 %15
            I(1, 253),                       // OpReturn
            I(1, 56),                        // OpFunctionEnd
        };
        const size_t words = sizeof mod / 4;
        size_t out_n = 0;
        uint32_t* out = lower_bitcast_half_to_unpack(mod, words, &out_n);
        assert(out != NULL && out_n > words && out[3] > mod[3]);
        int saw_import = 0, saw_v2f = 0, saw_bc = 0, saw_fc = 0, saw_nc = 0, saw_unpack = 0, saw_shuf = 0;
        for (size_t i = 5; i < out_n; i += out[i] >> 16) {
            const uint32_t* w = out + i;
            uint32_t n = w[0] >> 16, op = w[0] & 0xffff;
            assert(n && i + n <= out_n);
            if (op == 11) { saw_import = 1; assert(n == 6); }
            if (op == 23 && w[2] == 5 && w[3] == 2) saw_v2f = 1;
            if (op == 124 && w[2] == 15) saw_bc = 1;
            if (op == 115 && w[2] == 16) saw_fc = 1;
            if (op == 71 && w[1] == 16 && w[2] == 29) saw_nc = 1;
            if (op == 12 && w[4] == 62) saw_unpack++;
            if (op == 79 && w[2] == 16 && w[1] == 6) saw_shuf = 1;
        }
        assert(saw_import && saw_v2f && !saw_bc && !saw_fc && !saw_nc && saw_unpack == 2 && saw_shuf);
        assert(lower_bitcast_half_to_unpack(out, out_n, &out_n) == NULL);
        free(out);
#undef I
    }
    puts("Vulkan adapter: Maleoon 910 UnpackHalf2x16 lowering passed");

    // Dynamic-rendering framebuffer cache: reuses across scissor-narrowed renderAreas on the
    // same views and destroys cached framebuffers only when a referenced view is destroyed.
    {
        fb_test_created = fb_test_destroyed = 0;
        Device fbd = {.handle = (VkDevice)(uintptr_t)0x5001,
                      .CreateFramebuffer = fb_test_create,
                      .DestroyFramebuffer = fb_test_destroy,
                      .DestroyImageView = fb_test_noop_destroy_view};
        pthread_mutex_init(&fbd.lock, NULL);
        map_put(&devices, H(fbd.handle), &fbd);

        VkImageView v1 = (VkImageView)(uintptr_t)0x6001;
        VkImageView v2 = (VkImageView)(uintptr_t)0x6002;
        ImageFacts* f1 = calloc(1, sizeof *f1);
        ImageFacts* f2 = calloc(1, sizeof *f2);
        f1->format = f2->format = VK_FORMAT_B8G8R8A8_UNORM;
        f1->samples = f2->samples = VK_SAMPLE_COUNT_1_BIT;
        f1->width = f2->width = 2560;
        f1->height = f2->height = 1600;
        map_put(&views, H(v1), f1);
        map_put(&views, H(v2), f2);

        VkRenderPass rp = (VkRenderPass)(uintptr_t)0x7001;
        VkImageView pair[2] = {v1, v2};
        uint64_t h1 = fb_hash(rp, 2560, 1600, 1, 2, pair);
        VkFramebuffer fb1 = (VkFramebuffer)(uintptr_t)0x5001;
        fb_test_created = 1;
        assert(fb_cache_insert(&fbd, rp, 2560, 1600, 1, 2, pair, h1, fb1) == 1);
        assert(fbd.fb_count == 1 && f1->fb_refs == 1 && f2->fb_refs == 1);
        assert(fb_cache_lookup(&fbd, rp, 2560, 1600, 1, 2, pair, h1) == fb1);

        VkImageView dup[2] = {v1, v1};
        uint64_t h2 = fb_hash(rp, 1280, 800, 1, 2, dup);
        VkFramebuffer fb2 = (VkFramebuffer)(uintptr_t)0x5002;
        assert(fb_cache_insert(&fbd, rp, 1280, 800, 1, 2, dup, h2, fb2) == 1);
        assert(fbd.fb_count == 2 && f1->fb_refs == 3 && f2->fb_refs == 1);

        DestroyImageView(fbd.handle, v1, NULL);
        assert(fbd.fb_count == 0 && fb_test_destroyed == 2 && f2->fb_refs == 0);
        DestroyImageView(fbd.handle, v2, NULL);
        assert(fb_test_destroyed == 2);

        VkImageView untracked = (VkImageView)(uintptr_t)0x6999;
        uint64_t hu = fb_hash(rp, 64, 64, 1, 1, &untracked);
        assert(fb_cache_insert(&fbd, rp, 64, 64, 1, 1, &untracked, hu, fb1) == 0);
        assert(fbd.fb_count == 0);

        map_take(&devices, H(fbd.handle));
        pthread_mutex_destroy(&fbd.lock);
        puts("Vulkan adapter: framebuffer cache reuse and eviction passed");
    }

    // Dead-entry-aware flush_uds_if_view and O(1) flush_uds_if_set: destroying a view whose
    // deferred write was already overwritten by a newer write to the same slot must not flush,
    // and an unrelated set write must not flush either.
    {
        mock_uds_flush_calls = 0;
        Device ud = {.handle = (VkDevice)(uintptr_t)0x8001,
                     .coalesce_uds = 1,
                     .UpdateDescriptorSets = mock_count_uds,
                     .DestroyImageView = fb_test_noop_destroy_view};
        pthread_mutex_init(&ud.uds_lock, NULL);
        atomic_init(&ud.uds_pending, 0);
        map_put(&devices, H(ud.handle), &ud);

        VkDescriptorSet set1 = (VkDescriptorSet)(uintptr_t)0x9001;
        VkDescriptorSet set0 = (VkDescriptorSet)(uintptr_t)0x9002;
        VkImageView v_dead = (VkImageView)(uintptr_t)0x9101;
        VkImageView v_live = (VkImageView)(uintptr_t)0x9102;
        VkDescriptorImageInfo ii_dead = {VK_NULL_HANDLE, v_dead, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo ii_live = {VK_NULL_HANDLE, v_live, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w1 = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set1, 0, 5, 1,
                                   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii_dead, NULL, NULL};
        VkWriteDescriptorSet w2 = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set1, 0, 5, 1,
                                   VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii_live, NULL, NULL};
        UpdateDescriptorSets(ud.handle, 1, &w1, 0, NULL);
        UpdateDescriptorSets(ud.handle, 1, &w2, 0, NULL);
        assert(mock_uds_flush_calls == 0);

        // Unrelated set (e.g. set 0 buffer write) must not flush set 1.
        flush_uds_if_set(&ud, set0);
        assert(mock_uds_flush_calls == 0);

        // Superseded view must not flush.
        DestroyImageView(ud.handle, v_dead, NULL);
        assert(mock_uds_flush_calls == 0);

        // Live view must flush before destruction.
        DestroyImageView(ud.handle, v_live, NULL);
        assert(mock_uds_flush_calls == 1);

        map_take(&devices, H(ud.handle));
        free(ud.uds_entries);
        free(ud.uds_infos);
        free(ud.uds_writes);
        pthread_mutex_destroy(&ud.uds_lock);
        puts("Vulkan adapter: dead-entry UDS flush skipping passed");
    }

    // Pipeline cache persistence and Maleoon 910 default-variant pre-warming.
    {
        mock_pc_merges = mock_pc_get_calls = mock_gfx_pipe_calls = 0;
        mock_last_merge_dst = mock_last_merge_src = VK_NULL_HANDLE;
        Physical mp = {.adapted = 1, .coalesce_uds = 1};
        Device md = {.handle = (VkDevice)(uintptr_t)0x8002,
                     .physical = &mp,
                     .pipe_cache = (VkPipelineCache)(uintptr_t)0x8200,
                     .coalesce_uds = 1,
                     .CreatePipelineCache = mock_create_pc,
                     .GetPipelineCacheData = mock_get_pc_data,
                     .MergePipelineCaches = mock_merge_pc,
                     .CreateGraphicsPipelines = mock_create_gfx_pipes,
                     .DestroyPipeline = mock_destroy_pipe};
        pthread_rwlock_init(&md.pipe_cache_rwlock, NULL);
        pthread_mutex_init(&md.pipe_export_lock, NULL);
        md.pipe_cache_lock_init = 1;
        atomic_init(&md.pipe_cache_dirty, 0);
        map_put(&devices, H(md.handle), &md);

        // Loading a non-empty disk cache merges into device pipe_cache.
        uint8_t blob[4] = {1, 2, 3, 4};
        VkPipelineCacheCreateInfo pcci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, NULL, 0,
                                          sizeof blob, blob};
        VkPipelineCache caller_cache = VK_NULL_HANDLE;
        assert(CreatePipelineCache(md.handle, &pcci, NULL, &caller_cache) == VK_SUCCESS);
        assert(mock_pc_merges == 1 && mock_last_merge_dst == md.pipe_cache &&
               mock_last_merge_src == caller_cache);

        // Creating an extended-dynamic-state pipeline on Maleoon pre-warms its default variant.
        VkDynamicState ds_list[] = {VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
                                    VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
                                    VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_STENCIL_OP,
                                    VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE};
        VkPipelineDynamicStateCreateInfo dyn_info = {
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 8, ds_list};
        VkPipelineInputAssemblyStateCreateInfo ia = {
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
        VkPipelineViewportStateCreateInfo vs = {
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
        VkPipelineRasterizationStateCreateInfo rs = {
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, VK_FALSE, VK_FALSE,
            VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE,
            0.0f, 0.0f, 0.0f, 1.0f};
        VkGraphicsPipelineCreateInfo gpci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pInputAssemblyState = &ia,
            .pViewportState = &vs,
            .pRasterizationState = &rs,
            .pDynamicState = &dyn_info,
            .renderPass = (VkRenderPass)(uintptr_t)0x7777,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        assert(CreateGraphicsPipelines(md.handle, caller_cache, 1, &gpci, NULL, &pipe) == VK_SUCCESS);
        assert(pipe != VK_NULL_HANDLE && mock_gfx_pipe_calls == 1);
        assert(atomic_load_explicit(&md.pipe_cache_dirty, memory_order_acquire) == 1);
        Pipe* p = map_get(&pipes, H(pipe));
        State draw = {.front = VK_FRONT_FACE_CLOCKWISE, .depth_write = 1, .depth_compare = VK_COMPARE_OP_LESS};
        draw.stencil[0][1] = VK_STENCIL_OP_REPLACE;
        VkPipeline warmed = variant(p, &draw);
        draw.viewports = 1;
        assert(variant(p, &draw) == warmed && mock_gfx_pipe_calls == 1);
        assert(md.stat_prewarms == 1 && md.stat_draw_compile_ns == 0);
        draw.front = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        assert(variant(p, &draw) != warmed);
        draw.front = VK_FRONT_FACE_CLOCKWISE;
        draw.depth_test = 1;
        VkPipeline depth = variant(p, &draw);
        draw.depth_compare = VK_COMPARE_OP_GREATER;
        assert(variant(p, &draw) != depth);
        draw.depth_test = 0;
        assert(variant(p, &draw) == warmed);
        draw.stencil_test = 1;
        VkPipeline stencil = variant(p, &draw);
        draw.stencil[0][1] = VK_STENCIL_OP_ZERO;
        assert(variant(p, &draw) != stencil && mock_gfx_pipe_calls == 6);
        assert(md.stat_variants == 6 && md.stat_prewarms == 1);

        // Static enables still make the corresponding dynamic values significant.
        DestroyPipeline(md.handle, pipe, NULL);
        VkPipelineDepthStencilStateCreateInfo fixed = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE, .stencilTestEnable = VK_TRUE};
        gpci.pDepthStencilState = &fixed;
        dyn_info.dynamicStateCount = 6;
        assert(CreateGraphicsPipelines(md.handle, caller_cache, 1, &gpci, NULL, &pipe) == VK_SUCCESS);
        p = map_get(&pipes, H(pipe));
        draw.stencil_test = 0;
        VkPipeline active = variant(p, &draw);
        draw.depth_write = 0;
        assert(variant(p, &draw) != active);
        draw.depth_write = 1;
        draw.stencil[0][1] = VK_STENCIL_OP_INVERT;
        assert(variant(p, &draw) != active);
        puts("Vulkan adapter: Metal prewarm, depth, stencil and winding variants passed");

        // Exporting pipeline cache data merges dirty device pipe_cache back into caller cache once.
        size_t sz = 0;
        assert(GetPipelineCacheData(md.handle, caller_cache, &sz, NULL) == VK_SUCCESS);
        assert(sz == 16 && mock_pc_merges == 2 && mock_last_merge_dst == caller_cache &&
               mock_last_merge_src == md.pipe_cache);
        assert(GetPipelineCacheData(md.handle, caller_cache, &sz, NULL) == VK_SUCCESS);
        assert(mock_pc_merges == 2 && mock_pc_get_calls == 2);
        md.pipe_cache_dirty = 1;
        merge_result = VK_ERROR_OUT_OF_HOST_MEMORY;
        assert(GetPipelineCacheData(md.handle, caller_cache, &sz, NULL) == VK_SUCCESS);
        assert(md.pipe_cache_dirty && mock_pc_merges == 3);
        merge_result = VK_SUCCESS;
        assert(GetPipelineCacheData(md.handle, caller_cache, &sz, NULL) == VK_SUCCESS);
        assert(!md.pipe_cache_dirty && mock_pc_merges == 4);

        md.pipe_cache_dirty = finish_during_merge = 1;
        assert(GetPipelineCacheData(md.handle, caller_cache, &sz, NULL) == VK_SUCCESS);
        assert(md.pipe_cache_dirty && mock_pc_merges == 5);
        assert(GetPipelineCacheData(md.handle, caller_cache, &sz, NULL) == VK_SUCCESS);
        assert(!md.pipe_cache_dirty && mock_pc_merges == 6);
        puts("Vulkan adapter: concurrent prewarm during cache export passed");

        DestroyPipeline(md.handle, pipe, NULL);
        md.CreateRenderPass2 = make_pass;
        md.DestroyRenderPass = drop_pass;
        make_result = VK_SUCCESS;
        VkAttachmentDescription2 attachment = {.format = VK_FORMAT_D32_SFLOAT};
        VkAttachmentReference2 ref = {.attachment = VK_ATTACHMENT_UNUSED};
        VkSubpassDescription2 subs[2] = {{0}, {.pDepthStencilAttachment = &ref}};
        VkRenderPassCreateInfo2 rp = {.subpassCount = 2, .pSubpasses = subs,
                                      .attachmentCount = 1, .pAttachments = &attachment};
        dyn_info.dynamicStateCount = 8;
        gpci.subpass = 1;
        for (int has_depth = 0; has_depth <= 1; ++has_depth) {
            if (has_depth) ref.attachment = 0;
            assert(CreateRenderPass2(md.handle, &rp, NULL, &gpci.renderPass) == VK_SUCCESS);
            assert(CreateGraphicsPipelines(md.handle, caller_cache, 1, &gpci, NULL, &pipe) == VK_SUCCESS);
            p = map_get(&pipes, H(pipe));
            draw = (State){.front = VK_FRONT_FACE_CLOCKWISE};
            VkPipeline plain = variant(p, &draw);
            draw.depth_test = draw.depth_write = 1;
            draw.depth_compare = VK_COMPARE_OP_LESS;
            assert((variant(p, &draw) != plain) == has_depth);
            draw.cull = VK_CULL_MODE_BACK_BIT;
            assert(variant(p, &draw) != plain);
            DestroyPipeline(md.handle, pipe, NULL);
            DestroyRenderPass(md.handle, gpci.renderPass, NULL);
            assert(!atomic_load(&md.color_passes[hash64(H(gpci.renderPass)) & 255]));
        }
        assert(md.stat_color_pipes == 1);
        puts("Vulkan adapter: color-only variants, depth attachment and pass handle reuse passed");
        map_take(&devices, H(md.handle));
        pthread_mutex_destroy(&md.pipe_export_lock);
        pthread_rwlock_destroy(&md.pipe_cache_rwlock);
        puts("Vulkan adapter: pipeline cache persistence and Maleoon pre-warming passed");
    }
}
