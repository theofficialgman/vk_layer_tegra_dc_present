/* SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Copyright (C) 2026 theofficialgman
 * Copyright (C) 2026 gavin_darkglider
 * Copyright (C) 2026 Anthropic (Claude AI assistant contributions)
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor,
 * Boston, MA 02110-1301, USA.
 */

/*
 * flip_layer.c
 *
 * Vulkan implicit layer for NVIDIA Tegra L4T r32.x that fixes the broken
 * Vulkan-on-X11 present path by presenting directly through the display
 * controller's TEGRA_DC_EXT_FLIP4 ioctl instead of Vulkan WSI.
 *
 * BACKGROUND
 *
 * On Tegra L4T r32.x the Nvidia Vulkan ICD's WSI implementation for X11
 * does not produce vsync-locked presentation. Frames tear. This is a known
 * driver-side issue with no available fix from Nvidia (the BSP is EOL'd).
 * NVIDIA's own GL driver does NOT have this problem -- its uncomposited GL
 * swap path is genuinely tear-free (confirmed via kernel-side ioctl
 * tracing; see README.md) through some other, closed-source mechanism that
 * never touches FLIP4 at all. This is a Vulkan-WSI-specific bug, not a
 * platform-wide limitation.
 *
 * This layer replaces the WSI surface and swapchain with its own
 * implementation that presents by calling TEGRA_DC_EXT_FLIP4 directly on
 * the display controller device node (/dev/tegra_dc_N), the same kernel
 * ioctl NVIDIA's own drivers use under the hood. The application's Vulkan
 * rendering is untouched:
 *
 *   1. Allocates the swapchain images as ordinary OPTIMAL-tiled Vulkan
 *      images the application renders into exactly as it would real
 *      swapchain images.
 *   2. At vkQueuePresentKHR time: bridges the application's render-done
 *      semaphore, hands the image index to a worker thread via a
 *      single-slot mailbox, and returns.
 *   3. The worker (GPU-side, no CPU readback) dispatches a compute shader
 *      that converts the rendered content into the display controller's
 *      real block-linear (GOB) tiling layout in a raw exported buffer, then
 *      calls TEGRA_DC_EXT_FLIP4 with that buffer's dma-buf fd as buff_id.
 *   4. Bridges the worker's own completion back into a Vulkan semaphore so
 *      the next vkAcquireNextImageKHR correctly gates the application's
 *      re-use of the image.
 *
 * Entirely pure Vulkan in the data path -- no GL rendering, no GL texture
 * import, no cross-API interop of any kind. See the FLIP_TEST banner
 * comment below for the one remaining GL/GLX dependency (vsync pacing
 * only) and README.md for the full investigation and tearing-fix result.
 *
 * ARCHITECTURE
 *
 * One worker thread per swapchain. The application's render thread calls
 * Acquire/Present; Present hands work to the worker via a single-slot
 * mailbox and returns immediately. The worker does the GPU-side content
 * conversion described above, issues the FLIP4 ioctl, then blocks on the
 * actual hardware vblank via glXWaitVideoSyncSGI (FLIP4 itself does not
 * block for vblank, and pacing the worker to real display refresh is what
 * keeps frame delivery smooth) before processing the next pending frame.
 * This lets the worker thread sleep in the kernel during vsync, rather
 * than spinning in a busy wait. The technique is the same one KWin uses
 * for NVIDIA on X11 (see plugins/platforms/x11/standalone/glxbackend.cpp,
 * SGIVideoSyncVsyncMonitor) -- adapted here to pace FLIP4 rather than
 * glXSwapBuffers, which this layer never calls.
 *
 * vkAcquireNextImageKHR CPU-blocks the application on a per-image fence
 * that the worker signals once its bridge submit for that image completes;
 * this is what paces the app's render loop to real presentation rate.
 *
 * RUNTIME LIBRARY LOADING
 *
 * The .so does not link libGL, libGLX, or libX11. The Vulkan loader holds
 * an internal mutex during vkCreateInstance and dlopen()s implicit layers;
 * if our DT_NEEDED listed libGL, that library's constructor would run with
 * the loader mutex held, and on some systems that constructor calls back
 * into the loader, recursively deadlocking. We dlopen GL/X11 ourselves at
 * CreateSwapchain time (well past the loader-mutex window) and resolve
 * every function via dlsym into a table. See the lib_load() block.
 *
 * SYMBOL EXPORT
 *
 * Only vkNegotiateLoaderLayerInterfaceVersion is exported from the .so.
 * vkGetInstanceProcAddr and vkGetDeviceProcAddr are NOT — exporting them
 * causes the Vulkan loader's ICD-load path to resolve our symbols via
 * dlsym(RTLD_DEFAULT, "vkGetInstanceProcAddr") and re-enter our layer
 * recursively while the loader mutex is still held, deadlocking
 * vkCreateInstance. The loader doesn't need these symbols exported under
 * interface v2; it gets the function pointers from the
 * VkNegotiateLayerInterface struct that our negotiate fills in.
 *
 * BYPASS
 *
 * Setting the environment variable VK_TEGRA_DC_PRESENT_DISABLE=1 turns
 * the layer into a transparent passthrough. Useful for A/B testing the
 * native WSI against the layer-redirected one.
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdbool.h>
#include <inttypes.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <pthread.h>
#include <time.h>
#include <sys/syscall.h>

#define VK_USE_PLATFORM_XLIB_KHR 1
#define VK_USE_PLATFORM_XCB_KHR  1
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vk_icd.h>

#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glext.h>
#include <GL/glx.h>
#include <GL/glxext.h>
#include <X11/Xlib.h>
#include <X11/Xlib-xcb.h>
#include <X11/Xatom.h>
#include <X11/extensions/Xrandr.h>
#include <xcb/xcb.h>
#include <dlfcn.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

/* ----------------------------------------------------------------------- */
/* FLIP_TEST: prototype present backend. Replaces glXSwapBuffers with a
 * direct TEGRA_DC_EXT_FLIP4 ioctl on the display controller, to test
 * whether presenting real, GPU-fenced Vulkan-rendered content this way
 * avoids the tearing native vkQueuePresentKHR exhibits on this driver.
 * See README.md for the full result (short version: it doesn't -- FLIP4
 * tears at the same position/phase as native Vulkan, even called as
 * correctly as it can be from userspace).
 *
 * Architecture: entirely pure Vulkan in the data path, no GL at all.
 * create_gob_dest() exports a per-swapchain-image-slot buffer; the worker
 * thread dispatches gob_swizzle.comp (see create_gob_pipeline) to convert
 * the app's real OPTIMAL-tiled rendered image into that buffer in the
 * display controller's real block-linear (GOB) tiling layout (GPU-side, no
 * CPU readback) and hands its raw Vulkan-exported dma-buf fd to FLIP4
 * directly as buff_id -- no nvmap involvement at all, dma_buf_get() (what
 * tegra_dc_ext_pin_window() actually calls to resolve buff_id) works with
 * any dma-buf fd regardless of which subsystem exported it. tegra_dc_ext.h's
 * ioctls are plain syscalls via open()/ioctl(), no dlopen indirection needed
 * the way GL/X11 need (see RUNTIME LIBRARY LOADING below).
 *
 * The one remaining non-Vulkan dependency: a minimal GLX context is kept
 * alive purely to call glXWaitVideoSyncSGI for vsync pacing, since FLIP4
 * itself doesn't block for vblank and there's no already-proven non-GLX
 * vblank wait in this codebase. It does no rendering and touches no image
 * data. There's no fallback path -- this file exists specifically to test
 * FLIP4 (see README.md), so any setup failure (opening /dev/tegra_dc_1,
 * claiming the window, GLX_SGI_video_sync missing, etc.) fails the
 * swapchain outright rather than silently degrading to a different
 * presentation mechanism; see layer_CreateSwapchainKHR. */
#define __user
#include "tegra_dc_ext.h"
#include "gob_swizzle_spv.h"
#define DEFAULT_WIN_INDEX 1
#define FLIP_TEST_NVSYNCPT_INVALID ((__u32)-1)
/* ----------------------------------------------------------------------- */

/* RUNTIME LIBRARY LOADING
 *
 * We deliberately do NOT link against libGL, libGLX, or libX11 at build
 * time. The reason: implicit Vulkan layers are dlopen()'d by the Vulkan
 * loader while it holds an internal mutex during vkCreateInstance. If our
 * .so has DT_NEEDED entries for libGL, ld.so will recursively load libGL
 * before our constructors run, and libGL's own constructor (via the glvnd
 * dispatch path) calls back into the Vulkan loader to register vendor
 * support. That callback tries to acquire the same loader mutex that the
 * outer vkCreateInstance already holds — recursive deadlock.
 *
 * Observed symptom: Sascha Willems Vulkan samples hang inside
 * vkCreateInstance with a backtrace showing recursive entry into the
 * loader's createInstance through libGL's init path. RetroArch and vkcube
 * don't hit it because they happen to load libGL via other paths before
 * vkCreateInstance fires.
 *
 * Workaround: dlopen libGL/libGLX/libX11 ourselves at CreateSwapchain time
 * (when no loader mutex is held) and call every function through a table
 * of dlsym'd function pointers. The .so itself depends only on libc,
 * libdl, libpthread, and libvulkan headers (Vulkan calls go through the
 * layer dispatch, never linked).
 *
 * The macros after the LibTable struct redirect all GL/GLX/X11 calls in
 * the rest of this file to go through the table — minimal source-level
 * impact, but the link-time dependency vanishes. */

#define X11_FUNCS(M) \
    M(XInitThreads,      Status,  (void)) \
    M(XOpenDisplay,      Display*,(const char *)) \
    M(XCloseDisplay,     int,     (Display *)) \
    M(XInternAtom,       Atom,    (Display *, const char *, Bool)) \
    M(XCreateColormap,   Colormap,(Display *, Window, Visual *, int)) \
    M(XCreateWindow,     Window,  (Display *, Window, int, int, unsigned, unsigned, unsigned, int, unsigned, Visual *, unsigned long, XSetWindowAttributes *)) \
    M(XDestroyWindow,    int,     (Display *, Window)) \
    M(XFreeColormap,     int,     (Display *, Colormap)) \
    M(XFree,             int,     (void *)) \
    M(XMapWindow,        int,     (Display *, Window)) \
    M(XGetGeometry,      Status,  (Display *, Drawable, Window *, int *, int *, unsigned *, unsigned *, unsigned *, unsigned *)) \
    M(XGetWindowAttributes, Status, (Display *, Window, XWindowAttributes *)) \
    M(XResizeWindow,     int,     (Display *, Window, unsigned, unsigned)) \
    M(XFlush,            int,     (Display *)) \
    M(XTranslateCoordinates, Bool, (Display *, Window, Window, int, int, int *, int *, Window *)) \
    M(XGetWindowProperty, int,    (Display *, Window, Atom, long, long, Bool, Atom, Atom *, int *, unsigned long *, unsigned long *, unsigned char **)) \
    M(XQueryTree,        Status,  (Display *, Window, Window *, Window *, Window **, unsigned int *)) \
    M(XGetAtomName,      char*,   (Display *, Atom))

/* FLIP_TEST: runtime DC auto-detection (detect_dc_for_window). Resolved the
 * same dlopen+dlsym way as X11_FUNCS, for the same reason (avoids the
 * Vulkan-loader-mutex deadlock from link-time DT_NEEDED, see the block
 * comment above) -- libXrandr.so is not required for the rest of this file
 * to work, so its absence is handled gracefully (detect_dc_for_window
 * checks for NULL function pointers and returns -1, same as any other
 * detection failure), unlike libX11/libGL which are hard requirements. */
#define XRANDR_FUNCS(M) \
    M(XRRGetScreenResourcesCurrent, XRRScreenResources*, (Display *, Window)) \
    M(XRRFreeScreenResources,       void,                (XRRScreenResources *)) \
    M(XRRGetCrtcInfo,               XRRCrtcInfo*,        (Display *, XRRScreenResources *, RRCrtc)) \
    M(XRRFreeCrtcInfo,              void,                (XRRCrtcInfo *)) \
    M(XRRGetOutputInfo,             XRROutputInfo*,      (Display *, XRRScreenResources *, RROutput)) \
    M(XRRFreeOutputInfo,            void,                (XRROutputInfo *))

/* Only glViewport survives here -- everything else this macro used to
 * declare (texture/shader/buffer/program functions) belonged to the GL
 * blit-and-sample rendering path this file no longer has; see the
 * FLIP_TEST banner comment near the top of this file and README.md. */
#define GL_FUNCS(M) \
    M(glViewport,                void,    (GLint, GLint, GLsizei, GLsizei))

/* glXSwapBuffers is deliberately absent -- FLIP4 replaces it entirely, see
 * worker_thread_main. The rest are still needed for the minimal GLX
 * context this file keeps alive purely so glXWaitVideoSyncSGI (resolved
 * separately in resolve_gl_funcs) has a current drawable to query vblank
 * timing from. */
#define GLX_FUNCS(M) \
    M(glXChooseFBConfig,         GLXFBConfig*, (Display *, int, const int *, int *)) \
    M(glXGetVisualFromFBConfig,  XVisualInfo*, (Display *, GLXFBConfig)) \
    M(glXCreateNewContext,       GLXContext,   (Display *, GLXFBConfig, int, GLXContext, Bool)) \
    M(glXDestroyContext,         void,         (Display *, GLXContext)) \
    M(glXMakeCurrent,            Bool,         (Display *, GLXDrawable, GLXContext)) \
    M(glXGetProcAddressARB,      __GLXextFuncPtr, (const GLubyte *))

/* Generate function-pointer typedefs for each entry. */
#define DECL_TYPEDEF(name, ret, args) typedef ret (*PFN_##name)args;
X11_FUNCS(DECL_TYPEDEF)
GL_FUNCS (DECL_TYPEDEF)
GLX_FUNCS(DECL_TYPEDEF)
XRANDR_FUNCS(DECL_TYPEDEF)
#undef DECL_TYPEDEF

/* The pointer table, populated by lib_load(). */
typedef struct {
    void *handle_x11;
    void *handle_gl;
    void *handle_xrandr;
    void *handle_glx;
    bool  loaded;
#define DECL_FIELD(name, ret, args) PFN_##name name;
    X11_FUNCS(DECL_FIELD)
    GL_FUNCS (DECL_FIELD)
    GLX_FUNCS(DECL_FIELD)
    XRANDR_FUNCS(DECL_FIELD)
#undef DECL_FIELD
} LibTable;

static LibTable g_libs;
static pthread_mutex_t g_libs_lock = PTHREAD_MUTEX_INITIALIZER;

/* dlopen and resolve everything. Idempotent; safe to call from multiple
   threads. Called from CreateSwapchain (which is past the loader-mutex
   window that causes the deadlock if we'd been DT_NEEDED-linked). */
static bool lib_load(void) {
    pthread_mutex_lock(&g_libs_lock);
    if (g_libs.loaded) {
        pthread_mutex_unlock(&g_libs_lock);
        return true;
    }
    /* Open libraries. libX11 first (libGL pulls it transitively, but we want
       to control which version). RTLD_GLOBAL so GLX dispatch resolves any
       symbols it needs across the libraries. */
    g_libs.handle_x11 = dlopen("libX11.so.6", RTLD_LAZY | RTLD_GLOBAL);
    if (!g_libs.handle_x11) g_libs.handle_x11 = dlopen("libX11.so",   RTLD_LAZY | RTLD_GLOBAL);
    g_libs.handle_gl  = dlopen("libGL.so.1",  RTLD_LAZY | RTLD_GLOBAL);
    if (!g_libs.handle_gl)  g_libs.handle_gl  = dlopen("libGL.so",    RTLD_LAZY | RTLD_GLOBAL);
    g_libs.handle_glx = dlopen("libGLX.so.0", RTLD_LAZY | RTLD_GLOBAL);
    if (!g_libs.handle_glx) g_libs.handle_glx = g_libs.handle_gl;  /* libGL provides glX* on most stacks */
    /* FLIP_TEST: libXrandr for DC auto-detection -- not a hard requirement,
     * missing it just means detect_dc_for_window() returns -1 (caller
     * falls back to its own default). */
    g_libs.handle_xrandr = dlopen("libXrandr.so.2", RTLD_LAZY | RTLD_GLOBAL);
    if (!g_libs.handle_xrandr) g_libs.handle_xrandr = dlopen("libXrandr.so", RTLD_LAZY | RTLD_GLOBAL);

    if (!g_libs.handle_x11 || !g_libs.handle_gl) {
        fprintf(stderr, "[" "VK_LAYER_TEGRA_x11_present" "] lib_load: failed to dlopen libX11/libGL (%s)\n",
                dlerror());
        pthread_mutex_unlock(&g_libs_lock);
        return false;
    }

    /* Resolve each symbol. We try the GL handle first for GL/GLX, then GLX
       handle as fallback, then global. For X11 symbols, X11 handle. */
#define RESOLVE_X11(name, ret, args) \
    g_libs.name = (PFN_##name)dlsym(g_libs.handle_x11, #name); \
    if (!g_libs.name) g_libs.name = (PFN_##name)dlsym(RTLD_DEFAULT, #name);
#define RESOLVE_GL(name, ret, args) \
    g_libs.name = (PFN_##name)dlsym(g_libs.handle_gl, #name); \
    if (!g_libs.name) g_libs.name = (PFN_##name)dlsym(RTLD_DEFAULT, #name);
#define RESOLVE_GLX(name, ret, args) \
    g_libs.name = (PFN_##name)dlsym(g_libs.handle_glx, #name); \
    if (!g_libs.name) g_libs.name = (PFN_##name)dlsym(g_libs.handle_gl, #name); \
    if (!g_libs.name) g_libs.name = (PFN_##name)dlsym(RTLD_DEFAULT, #name);
#define RESOLVE_XRANDR(name, ret, args) \
    if (g_libs.handle_xrandr) g_libs.name = (PFN_##name)dlsym(g_libs.handle_xrandr, #name);
    X11_FUNCS(RESOLVE_X11)
    GL_FUNCS (RESOLVE_GL)
    GLX_FUNCS(RESOLVE_GLX)
    XRANDR_FUNCS(RESOLVE_XRANDR)
#undef RESOLVE_X11
#undef RESOLVE_GL
#undef RESOLVE_GLX
#undef RESOLVE_XRANDR

    /* Now that XInitThreads is resolved, call it before any other Xlib
       function fires. Xlib requires this to enable its internal locking
       when multiple threads use Xlib (our worker thread has its own
       Display, but Xlib's internal locking is still a process-wide thing).
       Has to be called before any other Xlib call in the process. */
    if (g_libs.XInitThreads) g_libs.XInitThreads();

    g_libs.loaded = true;
    pthread_mutex_unlock(&g_libs_lock);
    return true;
}

/* Source-level redirection: every callsite below that says glXXX(...) or
   XXX(...) for X11 functions becomes g_libs.glXXX(...) without source
   changes. */

#define XInitThreads              (g_libs.XInitThreads)
#define XOpenDisplay              (g_libs.XOpenDisplay)
#define XCloseDisplay             (g_libs.XCloseDisplay)
#define XInternAtom               (g_libs.XInternAtom)
#define XCreateColormap           (g_libs.XCreateColormap)
#define XCreateWindow             (g_libs.XCreateWindow)
#define XDestroyWindow            (g_libs.XDestroyWindow)
#define XFreeColormap             (g_libs.XFreeColormap)
#define XFree                     (g_libs.XFree)
#define XMapWindow                (g_libs.XMapWindow)
#define XGetGeometry              (g_libs.XGetGeometry)
#define XGetWindowAttributes      (g_libs.XGetWindowAttributes)
#define XResizeWindow             (g_libs.XResizeWindow)
#define XFlush                    (g_libs.XFlush)
#define XTranslateCoordinates     (g_libs.XTranslateCoordinates)
#define XGetWindowProperty        (g_libs.XGetWindowProperty)
#define XQueryTree                (g_libs.XQueryTree)
#define XGetAtomName               (g_libs.XGetAtomName)

#define XRRGetScreenResourcesCurrent (g_libs.XRRGetScreenResourcesCurrent)
#define XRRFreeScreenResources       (g_libs.XRRFreeScreenResources)
#define XRRGetCrtcInfo                (g_libs.XRRGetCrtcInfo)
#define XRRFreeCrtcInfo                (g_libs.XRRFreeCrtcInfo)
#define XRRGetOutputInfo              (g_libs.XRRGetOutputInfo)
#define XRRFreeOutputInfo             (g_libs.XRRFreeOutputInfo)

#define glViewport                (g_libs.glViewport)

#define glXChooseFBConfig         (g_libs.glXChooseFBConfig)
#define glXGetVisualFromFBConfig  (g_libs.glXGetVisualFromFBConfig)
#define glXCreateNewContext       (g_libs.glXCreateNewContext)
#define glXDestroyContext         (g_libs.glXDestroyContext)
#define glXMakeCurrent            (g_libs.glXMakeCurrent)
#define glXGetProcAddressARB      (g_libs.glXGetProcAddressARB)

/* The vendored vk_layer.h used to define VK_LAYER_EXPORT for us, but the
   modern Vulkan-Loader removed it in favor of the layer's own visibility
   control. Define it portably here. With -fvisibility=hidden in the
   Makefile, this attribute is what makes vkGetInstanceProcAddr,
   vkGetDeviceProcAddr, and vkNegotiateLoaderLayerInterfaceVersion the
   only externally visible symbols. */
#if defined(__GNUC__) && (__GNUC__ >= 4)
#  define VK_LAYER_EXPORT __attribute__((visibility("default")))
#else
#  define VK_LAYER_EXPORT
#endif

/* ----------------------------------------------------------------------- */
/* Configuration                                                           */
/* ----------------------------------------------------------------------- */

#define LAYER_NAME            "VK_LAYER_TEGRA_dc_present"

/* Hard technical cap on how many images a single swapchain can have --
 * PerImage images[] in the Swapchain struct below is a fixed-size array,
 * so this is a genuine implementation limit, unrelated to the real
 * driver's own minImageCount/maxImageCount. Those are queried fresh and
 * used directly wherever they matter (see
 * layer_GetPhysicalDeviceSurfaceCapabilitiesKHR and the image-count
 * clamp in layer_CreateSwapchainKHR) rather than being hardcoded here.
 *
 * There used to be a MIN_IMAGES "safety floor" constant too (3, then 2,
 * see README.md "Update 2026-08-17" and its "Update 2026-08-21"
 * correction) that silently raised every swapchain's image count above
 * what both the app requested and the driver actually required. Removed
 * 2026-08-21: once the capability query was fixed to stop reporting that
 * floor as if it were the driver's own minimum (same update), the floor
 * itself no longer served a purpose distinct from just clamping against
 * the driver's real minImageCount, which layer_CreateSwapchainKHR now
 * does directly. */
#define MAX_SWAPCHAIN_IMAGES   8

/* ----------------------------------------------------------------------- */
/* Logging                                                                 */
/* ----------------------------------------------------------------------- */

static int g_log_level = 1;   /* 0=silent, 1=warn/err, 2=info, 3=debug */
static FILE *g_log_fp = NULL;

/* Diagnostic mode: if VK_TEGRA_DC_PRESENT_DIAG=1 is set, every QueueSubmit
   is followed by DeviceWaitIdle. This catches GPU faults at the offending
   submit instead of letting them propagate to a later submit returning
   DEVICE_LOST. It's catastrophically slow (every submit becomes synchronous)
   and is only meant for one-shot fault localization. */
static bool g_diag_wait_after_submit = false;

/* VK_TEGRA_DC_PRESENT_TRACE_SYNC=1: log every touch of the per-image vk_render_done /
   gl_sample_done binary semaphores and worker_pending state, with a global
   sequence number and the calling thread's TID, so a multi-threaded app's
   actual interleaving can be reconstructed after a hang instead of guessed
   at from code reading. Added 2026-08-17 chasing a Play-emulator GPU hang
   in the MAILBOX displaced-image bookkeeping that survived two real fixes
   to the more obvious races -- suspected to be a third, thread-interleaving-
   dependent gap only a real trace can pin down. */
static bool g_trace_sync = false;
static uint64_t g_trace_seq = 0;
#define TRACE_SYNC(fmt, ...) do { \
    if (g_trace_sync) { \
        uint64_t _ts = __atomic_add_fetch(&g_trace_seq, 1, __ATOMIC_SEQ_CST); \
        LOG_INFO("SYNCTRACE#%" PRIu64 " tid=%d " fmt, _ts, (int)syscall(SYS_gettid), ##__VA_ARGS__); \
    } \
} while (0)

static void layer_log_init(void) {
    /* X11 threading initialization is deferred until lib_load() runs at
       CreateSwapchain time. We don't link libX11 directly anymore (see the
       big comment near the top of this file for the loader-deadlock
       rationale), so we can't call XInitThreads here. */

    const char *lvl = getenv("VK_TEGRA_DC_PRESENT_LOG");
    if (lvl) g_log_level = atoi(lvl);
    const char *diag = getenv("VK_TEGRA_DC_PRESENT_DIAG");
    if (diag && atoi(diag) == 1) {
        g_diag_wait_after_submit = true;
        fprintf(stderr, "[" LAYER_NAME "] DIAG MODE: DeviceWaitIdle after every submit (SLOW)\n");
    }
    const char *trace = getenv("VK_TEGRA_DC_PRESENT_TRACE_SYNC");
    if (trace && atoi(trace) == 1) {
        g_trace_sync = true;
        fprintf(stderr, "[" LAYER_NAME "] TRACE MODE: logging every semaphore touch (VERY VERBOSE)\n");
    }
    const char *path = getenv("VK_TEGRA_DC_PRESENT_LOG_FILE");
    if (path) {
        g_log_fp = fopen(path, "a");
        if (g_log_fp) setvbuf(g_log_fp, NULL, _IONBF, 0);
    }
    /* Make stderr unbuffered so log lines survive abnormal exit. */
    setvbuf(stderr, NULL, _IONBF, 0);
}

static void layer_logv(int lvl, const char *prefix, const char *fmt, va_list ap) {
    if (lvl > g_log_level) return;
    char buf[2048];
    int n = snprintf(buf, sizeof(buf), "[" LAYER_NAME " %s] ", prefix);
    if (n > 0 && n < (int)sizeof(buf))
        vsnprintf(buf + n, sizeof(buf) - n, fmt, ap);
    fputs(buf, stderr); fputc('\n', stderr);
    if (g_log_fp) { fputs(buf, g_log_fp); fputc('\n', g_log_fp); }
}

#define LOG_ERR(fmt, ...)   do { if (g_log_level >= 1) layer_log(1, "ERR",  fmt, ##__VA_ARGS__); } while (0)
#define LOG_WARN(fmt, ...)  do { if (g_log_level >= 1) layer_log(1, "WARN", fmt, ##__VA_ARGS__); } while (0)
#define LOG_INFO(fmt, ...)  do { if (g_log_level >= 2) layer_log(2, "info", fmt, ##__VA_ARGS__); } while (0)
#define LOG_DBG(fmt, ...)   do { if (g_log_level >= 3) layer_log(3, "dbg ", fmt, ##__VA_ARGS__); } while (0)

static void layer_log(int lvl, const char *prefix, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); layer_logv(lvl, prefix, fmt, ap); va_end(ap);
}

/* Log every non-success Vulkan result from a call our layer makes. */
#define VK_CHECK(call) ({ \
    VkResult _r = (call); \
    if (_r != VK_SUCCESS) layer_log(1, "VK", "%s:%d %s -> %d", __func__, __LINE__, #call, _r); \
    _r; \
})

/* ----------------------------------------------------------------------- */
/* Layer enable / disable                                                  */
/* ----------------------------------------------------------------------- */

static bool g_layer_disabled = false;

static void layer_check_disabled(void) {
    /* Matches the JSON manifest's disable_environment semantics: presence
     * disables regardless of value, since that's the loader-level gate
     * that decides whether this .so gets dlopen'd at all in the implicit-
     * layer case. Keeping this check value-agnostic too means there's
     * only one rule to document instead of two that can disagree. */
    const char *d = getenv("VK_TEGRA_DC_PRESENT_DISABLE");
    if (d) {
        g_layer_disabled = true;
        LOG_INFO("layer disabled via VK_TEGRA_DC_PRESENT_DISABLE (passthrough)");
    }
}

/* ----------------------------------------------------------------------- */
/* Dispatch tables                                                         */
/* ----------------------------------------------------------------------- */

typedef struct {
    /* From next layer / loader */
    PFN_vkGetInstanceProcAddr               GetInstanceProcAddr;
    PFN_vkDestroyInstance                   DestroyInstance;
    PFN_vkEnumeratePhysicalDevices          EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties       GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;

    /* WSI bits we override or pass through */
    PFN_vkCreateXlibSurfaceKHR              CreateXlibSurfaceKHR;
    PFN_vkCreateXcbSurfaceKHR               CreateXcbSurfaceKHR;
    PFN_vkDestroySurfaceKHR                 DestroySurfaceKHR;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR        GetPhysicalDeviceSurfaceSupportKHR;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR   GetPhysicalDeviceSurfaceCapabilitiesKHR;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR        GetPhysicalDeviceSurfaceFormatsKHR;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR   GetPhysicalDeviceSurfacePresentModesKHR;

    /* VK_KHR_get_surface_capabilities2 — newer "2" variants that take an
       extensible chain instead of plain output structs. PPSSPP and several
       other modern Vulkan apps prefer these. We have to intercept them too;
       otherwise the underlying driver answers based on its own (broken) WSI
       state, and the app gets a surface capabilities object that doesn't
       match what we report for the v1 variants. The result is the app
       configuring its swapchain for one set of capabilities and then trying
       to use it against a different set — typically a NULL deref on the
       framebuffer/image-view chain that depends on the mismatched format. */
    PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR  GetPhysicalDeviceSurfaceCapabilities2KHR;
    PFN_vkGetPhysicalDeviceSurfaceFormats2KHR       GetPhysicalDeviceSurfaceFormats2KHR;

    /* Only intercepted to translate our surface handle; NULL if the driver
       lacks them */
    PFN_vkGetPhysicalDeviceSurfaceCapabilities2EXT  GetPhysicalDeviceSurfaceCapabilities2EXT;
    PFN_vkGetPhysicalDevicePresentRectanglesKHR     GetPhysicalDevicePresentRectanglesKHR;
} InstanceDispatch;

typedef struct {
    PFN_vkGetDeviceProcAddr      GetDeviceProcAddr;
    PFN_vkDestroyDevice          DestroyDevice;
    PFN_vkDeviceWaitIdle         DeviceWaitIdle;
    PFN_vkGetDeviceQueue         GetDeviceQueue;
    PFN_vkQueueSubmit            QueueSubmit;
    PFN_vkQueueSubmit2KHR        QueueSubmit2;     /* NULL before Vulkan 1.3 */
    PFN_vkQueueSubmit2KHR        QueueSubmit2KHR;  /* NULL without VK_KHR_synchronization2 */
    PFN_vkQueueWaitIdle          QueueWaitIdle;

    PFN_vkCreateImage            CreateImage;
    PFN_vkDestroyImage           DestroyImage;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
    PFN_vkGetImageSubresourceLayout GetImageSubresourceLayout; /* capture_hidden_snapshot's
                                        readback -- real rowPitch may have padding. */
    PFN_vkAllocateMemory         AllocateMemory;
    PFN_vkFreeMemory             FreeMemory;
    PFN_vkMapMemory              MapMemory;   /* capture_hidden_snapshot only --
                                                  everything else here is DEVICE_LOCAL. */
    PFN_vkUnmapMemory            UnmapMemory;
    PFN_vkBindImageMemory        BindImageMemory;
    PFN_vkCreateSemaphore        CreateSemaphore;
    PFN_vkDestroySemaphore       DestroySemaphore;
    PFN_vkCreateFence            CreateFence;
    PFN_vkDestroyFence           DestroyFence;
    PFN_vkResetFences            ResetFences;
    PFN_vkWaitForFences          WaitForFences;
    PFN_vkGetFenceStatus         GetFenceStatus;

    PFN_vkGetMemoryFdKHR         GetMemoryFdKHR;
    PFN_vkCmdPipelineBarrier     CmdPipelineBarrier;
    PFN_vkCmdCopyImage           CmdCopyImage; /* capture_hidden_snapshot only. */
    PFN_vkEndCommandBuffer       EndCommandBuffer;
    /* Per-image command buffer used for the GOB compute dispatch. */
    PFN_vkCreateCommandPool      CreateCommandPool;
    PFN_vkDestroyCommandPool     DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers     FreeCommandBuffers;
    PFN_vkBeginCommandBuffer     BeginCommandBuffer;
    /* The buffer side of the GOB compute-shader destination -- see
     * create_gob_dest. */
    PFN_vkCreateBuffer              CreateBuffer;
    PFN_vkDestroyBuffer             DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkBindBufferMemory          BindBufferMemory;
    /* GOB-swizzle compute pipeline: converts the app's rendered OPTIMAL
     * image into a real block-linear byte buffer per-frame -- the
     * confirmed tear-free, correct-content present path. */
    PFN_vkCreateShaderModule         CreateShaderModule;
    PFN_vkDestroyShaderModule        DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout  CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout       CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout      DestroyPipelineLayout;
    PFN_vkCreateComputePipelines     CreateComputePipelines;
    PFN_vkDestroyPipeline            DestroyPipeline;
    PFN_vkCreateDescriptorPool       CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool      DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets     AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets       UpdateDescriptorSets;
    PFN_vkCreateImageView            CreateImageView;
    PFN_vkDestroyImageView           DestroyImageView;
    PFN_vkCmdBindPipeline            CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets      CmdBindDescriptorSets;
    PFN_vkCmdDispatch                CmdDispatch;
    PFN_vkCmdPushConstants           CmdPushConstants;
    PFN_vkCreateRenderPass       CreateRenderPass;
    /* v2 variants — core in Vulkan 1.2, also available as KHR extension.
       Vulkan 1.2 apps (e.g. Play PS2 emulator) use these instead of v1. */
    PFN_vkCreateRenderPass2      CreateRenderPass2;
    PFN_vkCreateRenderPass2      CreateRenderPass2KHR;

    /* The real WSI calls (we delegate format/presentmode queries to them
       sometimes, but otherwise we replace these completely). */
    PFN_vkCreateSwapchainKHR     CreateSwapchainKHR;
    PFN_vkDestroySwapchainKHR    DestroySwapchainKHR;
    PFN_vkGetSwapchainImagesKHR  GetSwapchainImagesKHR;
    PFN_vkAcquireNextImageKHR    AcquireNextImageKHR;
    PFN_vkQueuePresentKHR        QueuePresentKHR;
} DeviceDispatch;

/* ----------------------------------------------------------------------- */
/* Per-instance and per-device state, looked up by dispatch key            */
/* ----------------------------------------------------------------------- */

#define HASH_BUCKETS 64

typedef struct InstNode {
    void *key;
    VkInstance instance;
    InstanceDispatch d;
    /* True when no NVIDIA physical device was found at CreateInstance time.
       All surface creation and WSI calls for this instance pass through to
       the ICD unchanged so the layer is fully transparent for non-NVIDIA
       instances (llvmpipe, Mesa, etc.). */
    bool passthrough;
    struct InstNode *next;
} InstNode;
static InstNode *g_inst_table[HASH_BUCKETS];
static pthread_mutex_t g_inst_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct DevNode {
    void *key;
    VkDevice device;
    VkPhysicalDevice phys;
    /* When true this is a non-NVIDIA device.  d.GetDeviceProcAddr holds
       next_gdpa so layer_GetDeviceProcAddr can return the next layer's
       functions, making the layer fully transparent for this device.
       Only CreateSwapchainKHR and DestroyDevice are still intercepted to
       handle cleanup of state created by layer_CreateXlibSurfaceKHR /
       layer_CreateXcbSurfaceKHR (the icd_surface in our Surface*). */
    bool passthrough;
    /* Created without VK_KHR_swapchain or without memory export: its
       swapchains, if any, are native ones. Other devices are not affected. */
    bool no_flip;
    DeviceDispatch d;
    /* Loader callback that marks a queue or command buffer this layer got
       from the next layer itself as belonging to this device -- see
       set_loader_data. */
    PFN_vkSetDeviceLoaderData set_loader_data;
    VkPhysicalDeviceMemoryProperties memp;
    uint32_t graphics_qfi;
    VkQueue graphics_queue;      /* lazy-resolved */
    /* Queue submit serialization.

       VkQueue is "externally synchronized" — per the Vulkan spec, only one
       thread may call vkQueueSubmit on a given queue at a time. The app is
       responsible for that mutex, but our layer's own bridge submits in
       Acquire/Present also touch the queue. If the app has a separate render
       thread (PPSSPP does) that submits concurrently with our bridge, the
       Nvidia Tegra driver hits an internal race and the GPU faults — observed
       as DEVICE_LOST on subsequent submits.

       We serialize on a per-device mutex covering ALL submits — ours and the
       app's (through our layer_QueueSubmit wrapper). The app may have its
       own mutex too; that's fine, double-locking a single submit costs only
       a few ns. The point is that no submit from any source happens
       concurrently with another. */
    pthread_mutex_t submit_lock;
    int             submit_inflight;  /* DEBUG: should always be 0 or 1 */
    struct DevNode *next;
} DevNode;

/* The loader marks every VkQueue and VkCommandBuffer an app receives with
   its device's dispatch pointer, but it never sees the ones a layer gets
   by calling the next layer directly. The layer has to have those marked
   itself (loader-layer interface: "Creating New Dispatchable Objects").
   Without it, a layer below this one that looks its device up by dispatch
   key finds nothing and may crash. */
static VkResult set_loader_data(DevNode *dev, void *object) {
    if (!dev->set_loader_data) return VK_SUCCESS; /* loader gave no callback */
    return dev->set_loader_data(dev->device, object);
}

static VkResult alloc_cmdbuf(DevNode *dev, const VkCommandBufferAllocateInfo *cbai,
                              VkCommandBuffer *cb) {
    VkResult r = dev->d.AllocateCommandBuffers(dev->device, cbai, cb);
    return r == VK_SUCCESS ? set_loader_data(dev, *cb) : r;
}

static DevNode *g_dev_table[HASH_BUCKETS];
static pthread_mutex_t g_dev_lock = PTHREAD_MUTEX_INITIALIZER;

/* The Vulkan loader's "dispatch key" is the first sizeof(void*) bytes of
   the object — both VkInstance and VkDevice are dispatchable handles. */
/* The Vulkan loader's "dispatch key" is the first sizeof(void*) bytes of
   the dispatchable object — it points to the loader's per-{instance,device}
   dispatch table. ALL dispatchable handles derived from the same
   device share that pointer (the device, every VkQueue, every VkCommandBuffer
   from that device). We use it as a hash key so any of those handles can
   resolve back to our DevNode.

   Important: pass the handle itself, NOT &handle. The argument is a
   dispatchable handle (a pointer-typed value). We dereference it to read
   the first 8 bytes. */
static void *dispatch_key(const void *handle) {
    return *(void * const *)handle;
}

static unsigned bucket(void *k) {
    uintptr_t x = (uintptr_t)k;
    x ^= x >> 16; x *= 0x9E3779B1u; x ^= x >> 16;
    return (unsigned)(x & (HASH_BUCKETS - 1));
}

static InstNode *inst_lookup(void *key) {
    pthread_mutex_lock(&g_inst_lock);
    InstNode *n = g_inst_table[bucket(key)];
    while (n && n->key != key) n = n->next;
    pthread_mutex_unlock(&g_inst_lock);
    return n;
}
static void inst_insert(InstNode *n) {
    pthread_mutex_lock(&g_inst_lock);
    unsigned b = bucket(n->key); n->next = g_inst_table[b]; g_inst_table[b] = n;
    pthread_mutex_unlock(&g_inst_lock);
}
static void inst_remove(void *key) {
    pthread_mutex_lock(&g_inst_lock);
    unsigned b = bucket(key);
    InstNode **p = &g_inst_table[b];
    while (*p && (*p)->key != key) p = &(*p)->next;
    if (*p) { InstNode *n = *p; *p = n->next; free(n); }
    pthread_mutex_unlock(&g_inst_lock);
}

/* Returns any one tracked InstNode, for call sites that only have a
 * VkPhysicalDevice/VkDevice (no VkInstance) but need the instance-level
 * dispatch table -- e.g. to call GetPhysicalDeviceSurfaceCapabilitiesKHR
 * from inside CreateDevice/CreateSwapchainKHR. We don't track which
 * instance owns which physical device, so this just takes the first
 * entry in the table. Brittle for multi-instance apps but matches our
 * actual use. */
static InstNode *any_inst(void) {
    InstNode *in = NULL;
    pthread_mutex_lock(&g_inst_lock);
    for (int b = 0; b < HASH_BUCKETS && !in; b++)
        for (InstNode *n = g_inst_table[b]; n; n = n->next) { in = n; break; }
    pthread_mutex_unlock(&g_inst_lock);
    return in;
}

static DevNode *dev_lookup(void *key) {
    pthread_mutex_lock(&g_dev_lock);
    DevNode *n = g_dev_table[bucket(key)];
    while (n && n->key != key) n = n->next;
    pthread_mutex_unlock(&g_dev_lock);
    return n;
}
static void dev_insert(DevNode *n) {
    pthread_mutex_lock(&g_dev_lock);
    unsigned b = bucket(n->key); n->next = g_dev_table[b]; g_dev_table[b] = n;
    pthread_mutex_unlock(&g_dev_lock);
}
static void dev_remove(void *key) {
    pthread_mutex_lock(&g_dev_lock);
    unsigned b = bucket(key);
    DevNode **p = &g_dev_table[b];
    while (*p && (*p)->key != key) p = &(*p)->next;
    if (*p) { DevNode *n = *p; *p = n->next; free(n); }
    pthread_mutex_unlock(&g_dev_lock);
}

/* For queue->device lookup. Vulkan queues are dispatchable; their key is the
   parent device's. */

/* Serialized queue submit. Acquires dev->submit_lock, calls the driver's
   QueueSubmit, releases. This is the ONLY way our layer touches the queue —
   the app's submits go through layer_QueueSubmit which uses the same lock.

   The Vulkan spec requires external synchronization on the queue parameter
   to vkQueueSubmit: the application must ensure only one thread submits to
   a given queue at a time. We have to provide that synchronization for
   our own bridge submits AND for the app's submits going through our
   wrapper, because the app's render thread and our Acquire/Present can
   both end up on the same VkQueue. */
static VkResult queue_submit_locked(DevNode *dev, VkQueue queue,
                                    uint32_t submitCount,
                                    const VkSubmitInfo *pSubmits,
                                    VkFence fence) {
    pthread_mutex_lock(&dev->submit_lock);
#ifndef NDEBUG
    /* Sanity check: with the mutex held, exactly one thread should be in
       the critical section at a time. If this ever exceeds 1 the lock is
       broken. Production builds skip this check. */
    int n = __atomic_add_fetch(&dev->submit_inflight, 1, __ATOMIC_SEQ_CST);
    if (n != 1) {
        LOG_ERR("queue_submit_locked: %d threads inside lock simultaneously! "
                "(self=%lu queue=%p)",
                n, (unsigned long)pthread_self(), (void*)queue);
    }
#endif
    VkResult r = dev->d.QueueSubmit(queue, submitCount, pSubmits, fence);
#ifndef NDEBUG
    __atomic_sub_fetch(&dev->submit_inflight, 1, __ATOMIC_SEQ_CST);
#endif
    pthread_mutex_unlock(&dev->submit_lock);
    return r;
}

/* ----------------------------------------------------------------------- */
/* Surfaces                                                                */
/* ----------------------------------------------------------------------- */

typedef enum {
    SURF_XLIB,
    SURF_XCB,
} SurfaceKind;

typedef struct Surface {
    /* Magic value so we can recognize our own VkSurfaceKHR-shaped handles. */
    uint64_t magic;
    SurfaceKind kind;
    Display *dpy;            /* Xlib handle. For XCB-only apps, we open one ourselves. */
    bool owns_dpy;
    Window window;
    /* Real ICD-owned VkSurfaceKHR created alongside our wrapper.  Used
       when a non-NVIDIA device needs a valid ICD surface handle — the ICD
       does not know about our Surface* pointer.  Destroyed in
       DestroySurfaceKHR together with our wrapper. */
    VkSurfaceKHR icd_surface;
    VkInstance   icd_inst;
    /* The GLX context lives in the SwapchainData, not here, because it
       must match the GLXFBConfig of the rendering format and the app
       chooses format at swapchain creation time. */
    /* Temporary debug aid (see debug_log_fullscreen_sample) -- when this
       surface was created and when we last logged a fullscreen-state
       sample for it, so calls piggybacked on the app's own thread (e.g.
       GetPhysicalDeviceSurfaceCapabilitiesKHR) can throttle to ~200ms and
       stop after 10s without a separate polling thread. */
    struct timespec debug_create_time;
    struct timespec debug_last_log_time;
    /* Cached outcome of the most recent CreateSwapchainKHR gate decision
       for this surface (FLIP4 vs. fallback_to_native_swapchain) -- see
       surface_wants_flip4()'s comment for why capability/format/present-
       mode queries must answer from this cache instead of re-running the
       live gate checks on every call. sc_decision_valid is false only
       before this surface's first swapchain has ever been created. */
    bool sc_decision_valid;
    bool sc_wants_flip4;
} Surface;

#define SURFACE_MAGIC 0x53524654594c5253ULL  /* "SRFTYLSR" backwards-ish */

/* Cast a VkSurfaceKHR (non-dispatchable, 64-bit) into our Surface*. */
static Surface *as_surface(VkSurfaceKHR s) {
    Surface *p = (Surface *)(uintptr_t)s;
    if (!p || p->magic != SURFACE_MAGIC) return NULL;
    return p;
}

/* ----------------------------------------------------------------------- */
/* Swapchains                                                              */
/* ----------------------------------------------------------------------- */

typedef struct PerImage {
    VkImage          image;        /* app-facing OPTIMAL-tiled render target */
    VkDeviceMemory   memory;

    VkSemaphore      vk_render_done;  /* App's queue submit signals this when
                                         rendering into `image` is done; our
                                         copy command buffer waits on it. */
    VkSemaphore      gl_sample_done;  /* Signaled by our copy command buffer's
                                         submit once `image` is safe for the
                                         app to reuse; Vulkan waits on it at
                                         the next Acquire. Name kept from the
                                         real project this was copied from --
                                         no GL involved in signaling it here. */

    /* Per-image command buffer + fence the worker reuses every frame for
     * the GOB compute dispatch (worker_thread_main) that produces
     * gob_dst_buf below. */
    VkCommandBuffer  flip_cmdbuf;
    VkFence          flip_fence;
    uint64_t         flip_last_ns; /* diagnostic: wall-clock time this slot's
                                       gob_dst_buf was last used by FLIP4, to
                                       measure real reuse spacing (see
                                       worker_thread_main). 0 = never used. */

    /* Real per-frame content in the verified block-linear layout
     * (README.md, "GOB block-linear formula", 2026-08-16). gob_dst_buf/
     * gob_dst_mem/gob_dst_fd are the exported destination -- what actually
     * gets handed to FLIP4 as buff_id; gob_row_pitch is its win.stride
     * (see create_gob_dest). gob_src_view is a view into `image` (the
     * app's OPTIMAL-tiled render target) for the compute shader to
     * imageLoad from. gob_dset is this slot's descriptor set (src view +
     * dst buffer), allocated from Swapchain's shared gob_dpool. */
    VkBuffer         gob_dst_buf;
    VkDeviceMemory   gob_dst_mem;
    int              gob_dst_fd;
    VkDeviceSize     gob_row_pitch;
    VkImageView      gob_src_view;
    VkDescriptorSet  gob_dset;

    /* Per-image fence: used by vkAcquireNextImageKHR to provide CPU-side
       backpressure. Without this, Acquire returns immediately and the app's
       render loop is unblocked by the layer, causing it to spin at maximum
       framerate while the worker is the one waiting on vsync. With it,
       Acquire blocks on the fence until our bridge submit (which itself
       waits on gl_sample_done) completes — same semantic as real WSI
       Acquire which blocks until a swapchain image is genuinely free. */
    VkFence          acquire_fence;

    /* Tracking the acquire state.

       Vulkan's swapchain model says an acquired image is either in the
       app's possession or in the presentation engine. We treat it as:
         - "acquired by app" between Acquire and Present
         - "in flight" between Present and the moment the copy command
           buffer's submit (worker_thread_main) completes
         - "free" once that submit's fence signals

       We use gl_sample_done as the gate: when the app calls Acquire and
       requests image idx, we make the app's acquire semaphore wait on
       gl_sample_done[idx] via a bridge submit. */
    bool             acquired;        /* currently held by app */
} PerImage;

typedef struct Swapchain {
    uint64_t magic;
    DevNode *dev;
    Surface *surf;

    /* Properties */
    uint32_t      image_count;
    VkExtent2D    extent;
    VkFormat      format;
    VkColorSpaceKHR color_space;
    VkPresentModeKHR present_mode;
    /* Usage flags the app requested for swapchain images. We honor these
       (OR'd with what we need ourselves) when creating our images. PPSSPP
       in particular asks for INPUT_ATTACHMENT_BIT for its subpass effects;
       if we don't provide it, the app's later render passes / pipelines
       are valid at creation time but the GPU faults on use. */
    VkImageUsageFlags image_usage;

    PerImage      images[MAX_SWAPCHAIN_IMAGES];

    /* X / GLX resources owned by this swapchain.

       GLX requires the drawable's visual to match the GLX context's
       FBConfig visual. The application's surface window was created
       without GLX in mind and almost certainly has a visual that no GLX
       FBConfig matches — glXMakeCurrent on it returns BadMatch. We work
       around this by creating a child X window inside the app's window
       with our own chosen visual, sized to match the parent, and using
       that as the GLX drawable. The app never sees it; the X server
       composites it into the parent's area automatically. */
    GLXFBConfig   fbcfg;
    XVisualInfo  *visinfo;
    Colormap      child_colormap;
    Window        child_window;     /* the actual GLX drawable */
    GLXContext    glctx;
    bool          glctx_owned;
    /* The parent X window's actual size, refreshed each present from
       XGetGeometry. We resize the child window to match when it changes. */
    int           win_w, win_h;

    /* Worker's own X Display connection.

       Xlib is not thread-safe to share a single Display* across threads
       even with XInitThreads — the internal sequencer asserts if two
       threads make X requests concurrently. Our main thread uses
       sc->surf->dpy (the surface's Display) for swapchain setup and
       teardown; the worker thread uses its own dedicated connection
       (worker_dpy). The Window XID is a server-side ID and can be
       safely referenced from either connection. The GLX context is also
       a server-side object and can be made-current on the worker's
       connection. */
    Display      *worker_dpy;

    /* GLX_SGI_video_sync entrypoints. When available, the worker uses
       glXWaitVideoSyncSGI to block on the actual hardware vblank instead
       of relying on glXSwapBuffers to do so. NVIDIA's Tegra L4T r32.x
       implements glXSwapBuffers's vsync wait as a sched_yield() spin loop
       that pins the worker thread at ~100% CPU. glXWaitVideoSyncSGI does
       a real kernel-side vblank wait (DRM_IOCTL_WAIT_VBLANK or similar),
       so the thread actually sleeps. Pattern lifted from KWin's
       SGIVideoSyncVsyncMonitor — see
       plugins/platforms/x11/standalone/glxbackend.cpp in the KWin tree. */
    int  (*glXGetVideoSyncSGI )(unsigned int *count);
    int  (*glXWaitVideoSyncSGI)(int divisor, int remainder, unsigned int *count);

    /* "Presentation paused" text, drawn into sc->child_window (via
       glXSwapBuffers -- the only place this design ever calls it, since
       it's a one-shot draw on the hidden transition, not a per-frame
       cost) so the app's real X11 window isn't just black while the FLIP4
       overlay is transparent -- see draw_hidden_text()'s comment. Every
       GL entry point below GL 1.1 (i.e. all of these) needs resolving
       through glXGetProcAddressARB the same as glXWaitVideoSyncSGI above,
       since libGL is dlopen'd, never linked -- see the big block comment
       near the top of this file on why. */
    PFNGLCREATESHADERPROC             glCreateShader;
    PFNGLSHADERSOURCEPROC             glShaderSource;
    PFNGLCOMPILESHADERPROC            glCompileShader;
    PFNGLGETSHADERIVPROC              glGetShaderiv;
    PFNGLGETSHADERINFOLOGPROC         glGetShaderInfoLog;
    PFNGLCREATEPROGRAMPROC            glCreateProgram;
    PFNGLATTACHSHADERPROC             glAttachShader;
    PFNGLLINKPROGRAMPROC              glLinkProgram;
    PFNGLGETPROGRAMIVPROC             glGetProgramiv;
    PFNGLGETPROGRAMINFOLOGPROC        glGetProgramInfoLog;
    PFNGLUSEPROGRAMPROC               glUseProgram;
    PFNGLDELETESHADERPROC             glDeleteShader;
    PFNGLGENVERTEXARRAYSPROC          glGenVertexArrays;
    PFNGLBINDVERTEXARRAYPROC          glBindVertexArray;
    PFNGLGENBUFFERSPROC               glGenBuffers;
    PFNGLBINDBUFFERPROC               glBindBuffer;
    PFNGLBUFFERDATAPROC               glBufferData;
    PFNGLVERTEXATTRIBPOINTERPROC      glVertexAttribPointer;
    PFNGLENABLEVERTEXATTRIBARRAYPROC  glEnableVertexAttribArray;
    PFNGLACTIVETEXTUREPROC            glActiveTexture;
    PFNGLGETUNIFORMLOCATIONPROC       glGetUniformLocation;
    PFNGLUNIFORM1IPROC                glUniform1i;
    /* Deliberately absent from the global GLX_FUNCS table (see its own
       comment) since the normal frame path never swaps -- resolved here
       instead, specifically for draw_hidden_text's one-shot use. No PFN
       typedef exists for it (assumed statically linked normally), hence
       the hand-written signature. */
    void (*glXSwapBuffers)(Display *dpy, GLXDrawable drawable);
    /* Core GL 1.1 -- still need resolving (never linked), but glext.h
       doesn't provide PFN typedefs for these, so spelled out by hand. */
    void (*glGenTextures)(GLsizei n, GLuint *textures);
    void (*glBindTexture)(GLenum target, GLuint texture);
    void (*glTexImage2D)(GLenum target, GLint level, GLint internalformat,
                          GLsizei width, GLsizei height, GLint border,
                          GLenum format, GLenum type, const void *pixels);
    void (*glTexParameteri)(GLenum target, GLenum pname, GLint param);
    void (*glPixelStorei)(GLenum pname, GLint param);
    void (*glClearColor)(GLfloat r, GLfloat g, GLfloat b, GLfloat a);
    void (*glClear)(GLbitfield mask);
    void (*glDrawArrays)(GLenum mode, GLint first, GLsizei count);

    bool   text_ready; /* setup_hidden_text() succeeded -- gates whether
                           draw_hidden_text() is even attempted. */
    GLuint text_prog, text_vao, text_vbo, text_tex;
    GLint  text_tex_uniform;

    /* Background snapshot of the app's last rendered frame, shown behind
     * the "presentation paused" text instead of a plain color -- see
     * capture_hidden_snapshot()'s comment. snap_ready mirrors text_ready's
     * "resolved OK, but no content captured yet" vs "never even going to
     * work" distinction: snap_vk_ready gates whether the one-time Vulkan
     * readback resources exist at all; snap_tex_has_content gates whether
     * the GL texture actually holds a real captured frame yet (false
     * until the first hide transition actually captures one -- e.g. the
     * very first hide of a session, before any frame's been captured). */
    bool           snap_vk_ready;
    bool           snap_tex_has_content;
    VkImage        snap_image;
    VkDeviceMemory snap_mem;
    VkCommandBuffer snap_cmdbuf; /* allocated from the existing sc->flip_cpool --
                                     no separate pool needed, see setup_hidden_snapshot */
    VkFence        snap_fence;
    GLuint         bg_prog, bg_vao, bg_vbo, snap_tex;
    GLint          bg_tex_uniform;
    GLenum         snap_gl_format; /* GL_BGRA or GL_RGBA, from sc->format --
                                       see vk_format_to_gl_readback(). */

    /* Acquire ring */
    uint32_t      next_acquire;       /* round-robin starting point */

    /* Async present worker.

       Architecture: a dedicated thread owns the GLX context — made current
       once at thread start, never un-made until shutdown. This avoids the
       per-present cost of glXMakeCurrent and decouples the app's render
       thread from the worker's own presentation pacing: the content
       conversion (vkCmdCopyImage detile or the GOB compute shader), the
       FLIP4 ioctl, and the glXWaitVideoSyncSGI vblank wait that paces
       frame delivery (see the FLIP_TEST banner comment near the top of
       this file) all happen on this thread, not the app's. The app thread
       submits a job and returns immediately.

       Pending slot: a single image-index awaiting present, plus a flag.
       This single-slot design is the backpressure mechanism — if the
       worker hasn't finished the last present when the app calls Present
       again, the app blocks in the post until the slot frees. With NIMG=3
       images and triple-buffered render, normal usage stays fully
       pipelined. */
    pthread_t        worker;
    bool             worker_running;
    pthread_mutex_t  worker_lock;
    pthread_cond_t   worker_cv_pending;   /* worker waits on this when idle */
    pthread_cond_t   worker_cv_done;      /* app waits on this when posting to full slot */
    bool             worker_pending;      /* slot has work? */
    uint32_t         worker_pending_idx;  /* image index in pending slot */
    /* True from the moment worker_post() fills the pending slot until the
       worker's OWN per-frame submit (wait vk_render_done / signal
       gl_sample_done) for worker_pending_idx has completed. worker_pending
       itself stays true for the WHOLE frame (through the FLIP4 ioctl and
       vsync wait, well after the semaphores are drained) -- MAILBOX
       displacement must not key off worker_pending directly, or a
       worker_post() that lands after the worker has already consumed
       worker_pending_idx's semaphores (but hasn't finished the rest of the
       frame yet) "displaces" an image whose vk_render_done/gl_sample_done
       were already fully waited/signalled by the worker itself, and the
       resulting drop-cleanup double-signals gl_sample_done -- undefined
       behaviour, observed hanging the GPU (nvgpu channel-timeout watchdog).
       Found 2026-08-17 via VK_TEGRA_DC_PRESENT_TRACE_SYNC on the Play emulator: two
       earlier fixes to the acquire-side and lock-scope races only pushed
       the failure point later (8->12->9 frames) because this was the real,
       third gap. */
    bool             worker_pending_sem_live;
    bool             worker_quit;

    /* FLIP_TEST: direct FLIP4 present backend state (no-GL version). */
    int      flip_dc_fd;
    int      flip_win_index; /* VK_TEGRA_DC_PRESENT_WIN_INDEX, default DEFAULT_WIN_INDEX --
                                 see the comment where flip_dc_fd is opened */
    bool     flip_hidden; /* true once the worker has made the overlay window
                              transparent in response to surf->window either being
                              unmapped (minimized) or losing focus while still mapped
                              (alt-tabbed away from, no longer the exclusive fullscreen
                              window) -- see the map_state/is_wm_focused check next to
                              the resize check in worker_thread_main. Prevents
                              re-sending the transparent flip every frame, and gates
                              the real content FLIP4 call. */
    VkCommandPool flip_cpool;
    uint32_t flip_out_w, flip_out_h; /* clamped to fit the screen, 1:1 */

    /* Renders real per-frame content through the verified GOB block-linear
     * compute shader (gob_swizzle.comp) -- confirmed tear-free, correct
     * content, the only present path this layer uses. Shared pipeline
     * objects (one set for the whole swapchain); per-image descriptor
     * sets/buffers live on PerImage (see its gob_* fields). */
    VkDescriptorSetLayout gob_dsl;
    VkPipelineLayout      gob_pipeline_layout;
    VkPipeline            gob_pipeline;
    VkDescriptorPool      gob_dpool;
    long                  gob_block_height_log2; /* cached VK_TEGRA_DC_PRESENT_BLOCKHEIGHT_LOG2, default 4 */

    pthread_mutex_t lock;
} Swapchain;

#define SWAPCHAIN_MAGIC 0x5357415043484149ULL    /* "SWAPCHAI" — 8 bytes, fits uint64_t */
/* Set on a Swapchain* by layer_DestroySwapchainKHR instead of freeing the
 * struct -- see the comment there for why. Distinct from SWAPCHAIN_MAGIC so
 * as_swapchain() (which only recognizes live swapchains) correctly treats
 * a destroyed one as "not ours" for normal use, while is_dead_swapchain()
 * can still specifically identify it as a handle that WAS ours. */
#define SWAPCHAIN_MAGIC_DEAD 0x4445414444454144ULL /* "DEADDEAD" — 8 bytes, fits uint64_t */

static Swapchain *as_swapchain(VkSwapchainKHR s) {
    Swapchain *p = (Swapchain *)(uintptr_t)s;
    if (!p || p->magic != SWAPCHAIN_MAGIC) return NULL;
    return p;
}

/* True if this handle used to be one of our own Swapchain* structs and has
 * since been destroyed via layer_DestroySwapchainKHR. Entry points that
 * fall through to the real ICD for handles as_swapchain() doesn't
 * recognize (Acquire/Present/GetSwapchainImages/etc.) must check this
 * FIRST and return a real Vulkan error instead -- a handle that was ours
 * is NEVER a valid native ICD handle (we never created a real native
 * swapchain for it in the first place), so forwarding it to the ICD hands
 * it a completely foreign pointer the ICD has never seen and never
 * allocated. Found 2026-08-18: the Flatpak DDNet client crashed
 * (SIGSEGV deep inside libnvidia-glcore.so.32.3.1) doing exactly this --
 * its own render thread called vkAcquireNextImageKHR on a swapchain
 * another thread had already explicitly destroyed, a real race in that
 * app (calling any Vulkan function on an already-destroyed swapchain is
 * undefined behavior per spec), but our layer's forward-stale-handle-to-
 * ICD behavior turned that race into a hard crash instead of a
 * recoverable error -- confirmed absent without this layer (native WSI
 * ran the same app for 10+ seconds with no crash), so our own handling is
 * what needs to be more defensive here, independent of whether the app
 * itself has a bug. */
static bool is_dead_swapchain(VkSwapchainKHR s) {
    Swapchain *p = (Swapchain *)(uintptr_t)s;
    return p && p->magic == SWAPCHAIN_MAGIC_DEAD;
}

static void track_swapchain(Swapchain *sc);
static void untrack_swapchain(Swapchain *sc);
/* Forward-declared so worker_thread_main can call it for the per-frame
   focus-loss check (alt-tab detection) before its own definition, next to
   is_wm_fullscreen, later in the file. */
static bool is_wm_focused(Display *dpy, Window win);
/* Forward-declared so worker_thread_main can call it for the per-frame
   "does some other real window need to be visible right now" check,
   before its own definition (with the surface registry it reads) next to
   layer_CreateXlibSurfaceKHR/layer_CreateXcbSurfaceKHR later in the file --
   see that function's own comment for why is_wm_focused alone isn't
   enough. */
static bool other_mapped_surface_exists(Display *dpy, Window self_win);
/* Forward-declared so worker_thread_main can call it on the visible->hidden
   transition, before its own definition (with the rest of the "hidden
   overlay placeholder text" section) later in the file. */
static void draw_hidden_text(Swapchain *sc, int win_w, int win_h);
/* Forward-declared so worker_thread_main can call it on the visible->hidden
   transition (before draw_hidden_text, so the frame is captured before the
   text draws over it), before its own definition later in the file. */
static void capture_hidden_snapshot(DevNode *dev, Swapchain *sc, PerImage *pi);
/* Forward-declared so setup_hidden_snapshot (defined next to setup_hidden_text,
   which comes before this memory-type helper's own definition near the other
   per-image Vulkan resource creation code) can use it. */
static int find_memtype(const VkPhysicalDeviceMemoryProperties *p, uint32_t bits,
                        VkMemoryPropertyFlags want);
/* Forward-declared so layer_CreateSwapchainKHR can call it for
   ci->oldSwapchain cleanup (recreation handling) before its own definition
   later in the file. */
VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL
layer_DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                           const VkAllocationCallbacks *pAlloc);

/* ----------------------------------------------------------------------- */
/* GLX helpers                                                             */
/* ----------------------------------------------------------------------- */

/* Choose an FBConfig matching the requested swapchain format, purely so
   glXCreateNewContext/glXMakeCurrent have a valid, matching visual to work
   with -- GLX requires the drawable's visual to match the context's
   FBConfig or glXMakeCurrent returns BadMatch. Nothing is ever rendered
   through this context or this visual (see the FLIP_TEST banner comment
   near the top of this file): the actual displayed content comes from
   TEGRA_DC_EXT_FLIP4 driving a display-controller hardware plane directly,
   bypassing this window's normal X/compositor rendering entirely. The
   alpha/SRGB/depth preferences below (32-bit ARGB to avoid compositor
   black-border artifacts, etc.) were meaningful back when this layer
   actually rendered a GL-textured quad into this drawable for the
   compositor to blend -- now they most likely have zero effect on what the
   user sees, since there's no GL content in this drawable for a compositor
   to blend in the first place. Left in place as a harmless, still-correct
   choice rather than stripped down to "pick anything valid", since nobody
   has verified they're actually inert on every compositor -- worth
   revisiting if this file's remaining GL dependency is ever removed
   entirely.

   parent_depth, if nonzero, is a preference toward matching the X parent
   window's visual depth. */
static GLXFBConfig pick_fbconfig(Display *dpy, int screen, VkFormat fmt,
                                 int parent_depth, XVisualInfo **out_vi) {
    int red=8, green=8, blue=8, alpha=8;
    /* SRGB needs GLX_FRAMEBUFFER_SRGB_CAPABLE_ARB. */
    bool want_srgb = (fmt == VK_FORMAT_R8G8B8A8_SRGB || fmt == VK_FORMAT_B8G8R8A8_SRGB);

    int attrs[32]; int n = 0;
    attrs[n++] = GLX_X_RENDERABLE;     attrs[n++] = True;
    attrs[n++] = GLX_DRAWABLE_TYPE;    attrs[n++] = GLX_WINDOW_BIT;
    attrs[n++] = GLX_RENDER_TYPE;      attrs[n++] = GLX_RGBA_BIT;
    attrs[n++] = GLX_RED_SIZE;         attrs[n++] = red;
    attrs[n++] = GLX_GREEN_SIZE;       attrs[n++] = green;
    attrs[n++] = GLX_BLUE_SIZE;        attrs[n++] = blue;
    attrs[n++] = GLX_ALPHA_SIZE;       attrs[n++] = alpha;
    attrs[n++] = GLX_DEPTH_SIZE;       attrs[n++] = 0;
    attrs[n++] = GLX_DOUBLEBUFFER;     attrs[n++] = True;
    if (want_srgb) { attrs[n++] = GLX_FRAMEBUFFER_SRGB_CAPABLE_ARB; attrs[n++] = True; }
    attrs[n++] = None;

    int nfb = 0;
    GLXFBConfig *fbs = glXChooseFBConfig(dpy, screen, attrs, &nfb);
    if (!fbs || nfb == 0) {
        /* Retry without SRGB if that was the only constraint failing. */
        if (want_srgb) {
            int j = 0;
            while (attrs[j] != GLX_FRAMEBUFFER_SRGB_CAPABLE_ARB && attrs[j] != None) j++;
            if (attrs[j] != None) { attrs[j] = None; }
            fbs = glXChooseFBConfig(dpy, screen, attrs, &nfb);
        }
    }
    if (!fbs || nfb == 0) return NULL;

    /* Search returned FBConfigs for one whose visual matches the parent
       window's depth (if specified) or is depth 32 (see this function's
       top comment for why 32 is preferred, and why it likely no longer
       matters). Fall back to the first FBConfig if no match. */
    GLXFBConfig pick = fbs[0];
    XVisualInfo *pick_vi = glXGetVisualFromFBConfig(dpy, pick);
    int want_depth = (parent_depth == 32 || parent_depth == 24) ? parent_depth : 32;
    for (int i = 0; i < nfb; i++) {
        XVisualInfo *vi = glXGetVisualFromFBConfig(dpy, fbs[i]);
        if (!vi) continue;
        if (vi->depth == want_depth) {
            if (pick_vi) XFree(pick_vi);
            pick = fbs[i];
            pick_vi = vi;
            break;
        }
        XFree(vi);
    }
    /* If nothing matched our preferred depth, fall back to ANY 32-bit
       visual over matching the parent's depth exactly -- see this
       function's top comment. */
    if (pick_vi && pick_vi->depth != want_depth && want_depth != 32) {
        for (int i = 0; i < nfb; i++) {
            XVisualInfo *vi = glXGetVisualFromFBConfig(dpy, fbs[i]);
            if (!vi) continue;
            if (vi->depth == 32) {
                XFree(pick_vi);
                pick = fbs[i];
                pick_vi = vi;
                break;
            }
            XFree(vi);
        }
    }
    *out_vi = pick_vi;
    XFree(fbs);
    return pick;
}

static GLXContext create_glx_context(Display *dpy, GLXFBConfig fbc) {
    PFNGLXCREATECONTEXTATTRIBSARBPROC f =
        (PFNGLXCREATECONTEXTATTRIBSARBPROC)glXGetProcAddressARB((const GLubyte*)"glXCreateContextAttribsARB");
    if (f) {
        int a[] = {
            GLX_CONTEXT_MAJOR_VERSION_ARB, 3,
            GLX_CONTEXT_MINOR_VERSION_ARB, 3,
            GLX_CONTEXT_PROFILE_MASK_ARB, GLX_CONTEXT_CORE_PROFILE_BIT_ARB,
            None
        };
        GLXContext c = f(dpy, fbc, NULL, True, a);
        if (c) return c;
    }
    return glXCreateNewContext(dpy, fbc, GLX_RGBA_TYPE, NULL, True);
}

/* Worker thread main loop. Owns the GLX context for the swapchain's lifetime;
   the context is made current once at thread start and never released until
   the thread exits. The thread waits on worker_cv_pending for work, processes
   one frame at a time, and signals worker_cv_done when the slot is free.

   The worker opens its OWN X Display* connection (sc->worker_dpy) and uses
   that for all X operations. Sharing an Xlib Display* across threads is
   unsafe even with XInitThreads — the internal sequencer asserts. By giving
   the worker its own connection, X requests from both threads are
   independent. The Window and GLX context are server-side objects and can
   be referenced from any connection. */
static void *worker_thread_main(void *arg) {
    Swapchain *sc = (Swapchain *)arg;

    /* Open the worker's own X connection. The Window XID we're going to
       render into is the same; only the connection differs. */
    sc->worker_dpy = XOpenDisplay(NULL);
    if (!sc->worker_dpy) {
        LOG_ERR("worker_thread_main: XOpenDisplay failed");
        pthread_mutex_lock(&sc->worker_lock);
        sc->worker_running = false;
        pthread_cond_broadcast(&sc->worker_cv_done);
        pthread_mutex_unlock(&sc->worker_lock);
        return NULL;
    }

    if (!glXMakeCurrent(sc->worker_dpy, sc->child_window, sc->glctx)) {
        LOG_ERR("worker_thread_main: glXMakeCurrent failed at startup");
        XCloseDisplay(sc->worker_dpy); sc->worker_dpy = NULL;
        pthread_mutex_lock(&sc->worker_lock);
        sc->worker_running = false;
        pthread_cond_broadcast(&sc->worker_cv_done);
        pthread_mutex_unlock(&sc->worker_lock);
        return NULL;
    }

    /* No glXSwapIntervalEXT call needed -- glXSwapBuffers is never called
       in this design (FLIP4 replaces it entirely); only glXWaitVideoSyncSGI
       is used from this context, purely for vblank timing, and it doesn't
       consult the swap interval. */
    int last_win_w = sc->win_w, last_win_h = sc->win_h;
    glViewport(0, 0, last_win_w, last_win_h);

    for (;;) {
        /* Wait for work or shutdown. */
        pthread_mutex_lock(&sc->worker_lock);
        while (!sc->worker_pending && !sc->worker_quit)
            pthread_cond_wait(&sc->worker_cv_pending, &sc->worker_lock);
        if (sc->worker_quit) {
            pthread_mutex_unlock(&sc->worker_lock);
            break;
        }
        uint32_t idx = sc->worker_pending_idx;
        /* Claim this slot the instant it's dequeued, not later at the
           worker's own submit call: dequeuing already commits this idx to
           being processed (its vk_render_done WILL be waited on and
           gl_sample_done WILL be signaled by this iteration, unconditionally,
           once it reaches the submit below) -- there is real CPU work
           between dequeue and that submit (the XGetGeometry/resize check
           and command buffer recording just below, and for GOB_REAL the
           compute dispatch barriers). If a new worker_post() lands during
           that window and still sees worker_pending_sem_live true for this
           same idx (stale, not yet cleared), it displaces it and queues its
           OWN wait on vk_render_done -- racing the worker's own soon-to-be-
           issued wait on the identical, only-signaled-once semaphore.
           Whichever submit is issued second can never be satisfied and
           hangs the GPU (nvgpu channel-timeout watchdog). Clearing here,
           still under worker_lock from the dequeue above (no intervening
           unlock -- an unlock-then-relock would reopen the exact window
           this is closing), means by the time any later worker_post() can
           run, this slot is already correctly "not displaceable". Found
           2026-08-17 via VK_TEGRA_DC_PRESENT_TRACE_SYNC, Play emulator -- an earlier
           fix (clearing at submit-issue time) only handled the mirror-image
           ordering and left this one open. */
        sc->worker_pending_sem_live = false;
        pthread_mutex_unlock(&sc->worker_lock);
        TRACE_SYNC("worker dequeued idx=%u", idx);

        /* Refresh window size if changed. Cheap when unchanged. Use the
           worker's own Display* for these X calls. */
        uint32_t ww = 0, wh = 0;
        Window root; int wx, wy; unsigned int wb, wd;
        if (XGetGeometry(sc->worker_dpy, sc->surf->window, &root, &wx, &wy, &ww, &wh, &wb, &wd)) {
            if ((int)ww != last_win_w || (int)wh != last_win_h) {
                XResizeWindow(sc->worker_dpy, sc->child_window, ww, wh);
                XFlush(sc->worker_dpy);
                last_win_w = (int)ww; last_win_h = (int)wh;
                glViewport(0, 0, last_win_w, last_win_h);
            }
        }

        /* Detect minimize (unmap), losing WM focus while still mapped (e.g.
         * alt-tabbed to another window, no longer the exclusive fullscreen
         * window -- Xorg is now showing something else on top of it), OR a
         * popup belonging to THIS app appearing (e.g. Chromium's omnibox
         * dropdown or right-click context menu). FLIP4 presents via a raw
         * hardware overlay plane that ignores X11 window stacking (see
         * README's "when it engages" section), so without this check the
         * overlay just keeps covering whatever the user actually needs to
         * see, in all three cases -- confirmed 2026-09-13/19, reported by
         * user. Checked on the same worker_dpy round trip as the resize
         * check just above, so the map_state check adds only one extra
         * request.
         *
         * is_wm_focused (a _NET_WM_STATE fetch, the same property
         * CreateSwapchainKHR's FULLSCREEN GATE already relies on for
         * FULLSCREEN, just a different atom) catches real alt-tabs to an
         * unrelated application, but is blind to same-app popups: KWin
         * never touches _NET_WM_STATE_FOCUSED or _NET_ACTIVE_WINDOW for an
         * override-redirect window at all, confirmed directly (Chromium's
         * context menu moved neither), so a WM-focus-only check simply
         * never reacts to that class of popup. other_mapped_surface_exists
         * catches those instead, by checking this layer's own registry of
         * every window it has a Vulkan surface for -- see its own comment
         * for the full reasoning and the known "second independent
         * top-level window" imprecision it accepts. The two checks are
         * complementary, not redundant: neither alone covers both cases. */
        {
            XWindowAttributes wattr;
            bool now_unmapped = false;
            if (XGetWindowAttributes(sc->worker_dpy, sc->surf->window, &wattr))
                now_unmapped = (wattr.map_state != IsViewable);
            /* Only need the (relatively) more expensive focus/popup checks
               while still mapped -- an unmapped window is unambiguously
               hidden already. */
            bool now_focused = now_unmapped ? false : is_wm_focused(sc->worker_dpy, sc->surf->window);
            bool now_other_visible = now_unmapped ? false :
                other_mapped_surface_exists(sc->worker_dpy, sc->surf->window);
            bool now_hidden = now_unmapped || !now_focused || now_other_visible;
            if (now_hidden && !sc->flip_hidden) {
                /* FIRST ATTEMPT (2026-09-13, kept as a record): index = -1
                 * with an otherwise-zeroed windowattr, hoping it meant
                 * "disable this window slot" the way it does in several
                 * other DC driver families -- confirmed WRONG empirically,
                 * tegra_dc_ext_flip() on THIS driver rejects it with
                 * -EINVAL. Nothing in tegra_dc_ext.h documents index<0
                 * behavior for FLIP4 (only GET_WINDOW/PUT_WINDOW use it as
                 * a plain window number), so this was a guess, and the
                 * driver didn't accept it.
                 *
                 * Working mechanism: a NORMAL, fully-valid flip -- same
                 * window index, same geometry/format/blocklinear fields as
                 * the real content flip below -- but with blending enabled
                 * and global_alpha=0, requiring TEGRA_DC_EXT_FLIP_FLAG_
                 * GLOBAL_ALPHA per that field's own doc comment. This is
                 * the exact mechanism bug #2 in this file's own "Bugs
                 * found and fixed" history already proved controls real
                 * per-pixel transparency on this driver (global_alpha=0
                 * there caused real correct pixel data to render fully
                 * invisible, found the hard way as a bug -- deliberately
                 * reused here as the fix). Content doesn't matter (fully
                 * transparent either way), so this reuses images[idx]'s
                 * already-exported gob_dst_fd rather than needing a fresh
                 * buffer -- exported once at swapchain creation, valid
                 * for the swapchain's whole lifetime regardless of
                 * whether this frame's compute dispatch below runs. */
                PerImage *dpi = &sc->images[idx];
                struct tegra_dc_ext_flip_windowattr dwin = {0};
                dwin.index = sc->flip_win_index;
                dwin.buff_id = (__u32)dpi->gob_dst_fd;
                dwin.blend = TEGRA_DC_EXT_BLEND_PREMULT;
                dwin.stride = (__u32)dpi->gob_row_pitch;
                dwin.pixformat = TEGRA_DC_EXT_FMT_T_A8R8G8B8;
                dwin.w = sc->flip_out_w << 12;
                dwin.h = sc->flip_out_h << 12;
                dwin.out_x = 0; dwin.out_y = 0;
                dwin.out_w = sc->flip_out_w; dwin.out_h = sc->flip_out_h;
                dwin.z = 255;
                dwin.global_alpha = 0; /* fully transparent */
                dwin.flags |= TEGRA_DC_EXT_FLIP_FLAG_BLOCKLINEAR |
                              TEGRA_DC_EXT_FLIP_FLAG_GLOBAL_ALPHA;
                dwin.block_height_log2 = (__u8)sc->gob_block_height_log2;
                dwin.swap_interval = 1;
                dwin.pre_syncpt_id = FLIP_TEST_NVSYNCPT_INVALID;
                struct tegra_dc_ext_flip_4 dflip = {0};
                dflip.win = (__u64)(uintptr_t)&dwin;
                dflip.win_num = 1;
                dflip.post_syncpt_fd = -1;
                if (ioctl(sc->flip_dc_fd, TEGRA_DC_EXT_FLIP4, &dflip) < 0)
                    LOG_WARN("transparent flip on hide failed: %m");
                else
                    LOG_INFO("window %s -- overlay window made transparent",
                             now_unmapped ? "unmapped (minimized)"
                             : !now_focused ? "lost focus (no longer exclusive fullscreen)"
                                            : "another window of this app needs to be visible (popup/dropdown)");
                if (dflip.post_syncpt_fd >= 0) close(dflip.post_syncpt_fd);
                /* The transparent DC flip above only stops the FLIP4
                 * overlay from covering the desktop -- it does nothing
                 * for the app's own X11 window, which (see
                 * draw_hidden_text's comment) has never had anything
                 * real drawn into it and would otherwise just be black
                 * underneath. Capture the app's current frame as the
                 * background (best-effort; degrades to a plain color if
                 * it fails or was never set up), then paint the
                 * placeholder message over it now that it's about to
                 * actually become visible. dpi is THIS frame's image --
                 * the most recent one the app actually rendered. */
                capture_hidden_snapshot(sc->dev, sc, dpi);
                draw_hidden_text(sc, last_win_w, last_win_h);
                sc->flip_hidden = true;
            } else if (!now_hidden && sc->flip_hidden) {
                /* No explicit re-enable call needed -- the real content
                 * FLIP4 call below runs unconditionally once flip_hidden
                 * is false again, and that's what actually re-enables the
                 * window (real index, real buff_id). */
                LOG_INFO("window mapped and focused again -- resuming overlay presentation");
                sc->flip_hidden = false;
            }
        }

        {
            /* FLIP_TEST (no-GL): pure Vulkan. One command buffer does the
             * whole job -- barrier the app's OPTIMAL image to a copy
             * source, vkCmdCopyImage it (GPU-side detile, no CPU
             * readback, no GL top/bottom flip convention to fight) into
             * our separate LINEAR exportable image, barrier the app's
             * image back to the layout the app/layer's own barrier
             * rewriting expects it in between uses, then present via
             * FLIP4. Waits on vk_render_done and signals gl_sample_done
             * directly as plain Vulkan semaphores -- no cross-API import
             * needed since we never leave Vulkan. */
            DeviceDispatch *d = &sc->dev->d;
            PerImage *pi = &sc->images[idx];

            /* Diagnostic: how much real time elapsed since this specific
             * slot's flip_image was last used, i.e. how much margin exists
             * before we overwrite a buffer that might still be what the
             * display is scanning out. Logged for the first several
             * reuses of each slot only, to avoid flooding. */
            {
                struct timespec _ts; clock_gettime(CLOCK_MONOTONIC, &_ts);
                uint64_t _now = (uint64_t)_ts.tv_sec * 1000000000ULL + (uint64_t)_ts.tv_nsec;
                static int _reuse_log_count = 0;
                if (pi->flip_last_ns != 0 && _reuse_log_count < 20) {
                    LOG_DBG("slot idx=%u reuse gap = %.2f ms",
                             idx, (double)(_now - pi->flip_last_ns) / 1e6);
                    _reuse_log_count++;
                }
                pi->flip_last_ns = _now;
            }

            d->ResetFences(sc->dev->device, 1, &pi->flip_fence);

            VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            d->BeginCommandBuffer(pi->flip_cmdbuf, &cbbi);

            /* Dispatch gob_swizzle.comp to convert this frame's rendered
               content (pi->image, OPTIMAL) into the real block-linear
               layout (pi->gob_dst_buf). The app's own rendering already
               left pi->image in SHADER_READ_ONLY_OPTIMAL (per the layer's
               normal barrier rewriting); transition to GENERAL for the
               storage-image read, dispatch, transition back. */
            VkImageMemoryBarrier to_general = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
            to_general.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_general.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_general.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_general.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            to_general.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_general.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_general.image = pi->image;
            to_general.subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            d->CmdPipelineBarrier(pi->flip_cmdbuf, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &to_general);

            d->CmdBindPipeline(pi->flip_cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE, sc->gob_pipeline);
            d->CmdBindDescriptorSets(pi->flip_cmdbuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     sc->gob_pipeline_layout, 0, 1, &pi->gob_dset, 0, NULL);
            uint32_t pc[4] = {
                sc->extent.width, sc->extent.height,
                (uint32_t)sc->gob_block_height_log2,
                (sc->extent.width * 4 + 63) / 64, /* round up -- must match
                    create_gob_dest's gobs_wide */
            };
            d->CmdPushConstants(pi->flip_cmdbuf, sc->gob_pipeline_layout,
                                VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            d->CmdDispatch(pi->flip_cmdbuf,
                           (sc->extent.width + 15) / 16, (sc->extent.height + 7) / 8, 1);

            VkImageMemoryBarrier to_shader = to_general;
            to_shader.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_shader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_shader.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            to_shader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            d->CmdPipelineBarrier(pi->flip_cmdbuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &to_shader);

            d->EndCommandBuffer(pi->flip_cmdbuf);

            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &pi->vk_render_done;
            si.pWaitDstStageMask = &wait_stage;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &pi->flip_cmdbuf;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &pi->gl_sample_done;

            /* worker_pending_sem_live for this idx was already cleared at
               dequeue time (see the comment there) -- by this point the
               slot is long since not displaceable, so nothing further to
               update here. */
            TRACE_SYNC("worker idx=%u submit: wait vk_render_done, signal gl_sample_done", idx);
            VkResult sr = queue_submit_locked(sc->dev, sc->dev->graphics_queue, 1, &si, pi->flip_fence);
            if (sr == VK_SUCCESS) {
                d->WaitForFences(sc->dev->device, 1, &pi->flip_fence, VK_TRUE, UINT64_MAX);
                TRACE_SYNC("worker idx=%u flip_fence signaled", idx);
            } else {
                LOG_WARN("copy QueueSubmit failed: %d", sr);
            }

            /* Wait for vblank AFTER FLIP4, not before -- default as of
               2026-08-18. FLIP4 is called the instant content is ready
               instead of being gated behind a full extra vblank wait
               first, giving up to ~1 vblank interval (~16ms) less
               "content ready to visible" latency (see the "Wait for
               vblank HERE, right before FLIP4" comment in the branch
               below, still present and selected by
               VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP=0, for the mechanism and history:
               this exact ordering previously caused a consistent
               mid-frame tear on an earlier driver, and was moved before
               FLIP4 to fix it). Re-tested 2026-08-18 against vkgears
               -fullscreen and gears -f -vs, both tear-free -- the driver
               was changed since the original finding, so this is
               plausibly driver-version-dependent rather than a universal
               property of the hardware/ioctl combination. Set
               VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP=0 to revert to the more
               conservative before-FLIP4 ordering if tearing reappears
               (different driver, heavier scene, system load, etc. could
               all shrink the deferred kernel worker's margin before the
               next vblank). */
            static int wait_after_flip = -1;
            if (wait_after_flip < 0) {
                const char *e = getenv("VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP");
                wait_after_flip = e ? (atoi(e) != 0 ? 1 : 0) : 1;
                LOG_INFO("SGI vblank wait ordering: %s",
                         wait_after_flip ? "after FLIP4 (default, lower latency)"
                                          : "before FLIP4 (VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP=0, more conservative)");
            }

            /* VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP=0 (opt-out from the 2026-08-18
             * default -- see the wait_after_flip comment above): wait
             * for vblank HERE, right before FLIP4, instead of after.
             * Gives the driver maximum lead time before the *next*
             * vblank to latch the new buffer, instead of calling
             * FLIP4 at an arbitrary phase (whenever the copy above
             * happened to finish) and only pacing the *next* loop
             * iteration. This ordering was the default until
             * 2026-08-18: an earlier driver produced a tear
             * consistently mid-frame instead of at the top with the
             * after-FLIP4 ordering -- exactly the signature of
             * flipping at a fixed but not-vblank-aligned offset into
             * each frame interval -- which is why this wait moved
             * here in the first place. Re-test with
             * VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP=0 if the current default
             * starts tearing on some driver/scene/load combination. */
            if (!wait_after_flip &&
                sc->glXWaitVideoSyncSGI && sc->present_mode != VK_PRESENT_MODE_IMMEDIATE_KHR) {
                unsigned int count = 0;
                if (sc->glXGetVideoSyncSGI(&count) == 0)
                    sc->glXWaitVideoSyncSGI(2, (count + 1) & 1, &count);
                else
                    sc->glXWaitVideoSyncSGI(2, 0, &count);
            }

            /* Skip the real content flip entirely while hidden (minimized,
             * or mapped but unfocused/alt-tabbed away -- see the
             * map_state/is_wm_focused check above) -- the overlay is
             * already made transparent by the one-shot flip sent on the
             * visible->hidden edge, and calling FLIP4 again here would
             * just re-show it with this frame's buffer, undoing that. The
             * vblank wait below still runs unconditionally so the app's
             * frame submission stays paced to the display refresh instead
             * of running unthrottled while hidden. */
            if (!sc->flip_hidden) {
            struct tegra_dc_ext_flip_windowattr win = {0};
            win.index = sc->flip_win_index;
            /* tegra_dc_ext_pin_window() (util.c) resolves buff_id via
             * dma_buf_get(fd) against the CALLING PROCESS's own fd table --
             * it wants a dma-buf fd, not an nvmap handle number. This is
             * the raw Vulkan-exported fd; no nvmap import step needed at
             * all, dma_buf_get() works with any dma-buf regardless of
             * which subsystem exported it. */
            win.buff_id = (__u32)pi->gob_dst_fd;
            win.blend = TEGRA_DC_EXT_BLEND_NONE;
            win.offset = 0;
            win.stride = (__u32)pi->gob_row_pitch; /* rounded-up GOB row
                pitch -- see create_gob_dest's gobs_wide comment. */
            win.pixformat = TEGRA_DC_EXT_FMT_T_A8R8G8B8;
            win.w = sc->flip_out_w << 12;
            win.h = sc->flip_out_h << 12;
            /* out_x/out_y are relative to the target DISPLAY's own origin,
               not the X11 root window's -- 0,0 is only correct because
               layer_CreateSwapchainKHR's FULLSCREEN GATE already confirmed
               this window covers its target CRTC entirely (or the caller
               explicitly opted out via VK_TEGRA_DC_PRESENT_ALLOW_WINDOWED, in which
               case this is a known-wrong position, expected for that
               diagnostic use). Do not remove the gate and expect this to
               still be correct for a windowed app. */
            win.out_x = 0; win.out_y = 0;
            win.out_w = sc->flip_out_w; win.out_h = sc->flip_out_h;
            win.z = 255;
            win.global_alpha = 255; /* fully opaque -- driver enables alpha
                                        blending at any value != 255, and
                                        zero-init left this at 0 (fully
                                        transparent). NOTE: kprobe capture
                                        of NVIDIA's own tear-free fullscreen
                                        FLIP4 calls showed alpha=0 with
                                        flags lacking TEGRA_DC_EXT_FLIP_FLAG_
                                        GLOBAL_ALPHA (1<<4) -- so global_alpha
                                        is gated by that flag bit and this
                                        assignment is likely a harmless no-op
                                        either way, not the real opacity
                                        mechanism. Left as-is; unrelated to
                                        the blocklinear flags below. */
            /* flags=0x20 + swap_interval=1 match NVIDIA's own captured
               values exactly (kprobe on tegra_dc_ext_flip(), 2026-08-16,
               fullscreen glxgears, tear-free) -- required for the DC to
               interpret gob_dst_buf's content as block-linear rather than
               pitch-linear. block_height_log2 is sc->gob_block_height_log2,
               cached from VK_TEGRA_DC_PRESENT_BLOCKHEIGHT_LOG2 at swapchain creation
               (same value the gob_swizzle.comp dispatch above used). */
            win.flags |= TEGRA_DC_EXT_FLIP_FLAG_BLOCKLINEAR;
            win.block_height_log2 = (__u8)sc->gob_block_height_log2;
            win.swap_interval = 1;
            win.pre_syncpt_id = FLIP_TEST_NVSYNCPT_INVALID; /* (s32)0 >= 0
                would make the driver wait on syncpoint 0, which is
                invalid -- spams dmesg and never signals. */

            struct tegra_dc_ext_flip_4 flip = {0};
            flip.win = (__u64)(uintptr_t)&win;
            flip.win_num = 1;
            flip.post_syncpt_fd = -1;

            /* Direct timing of the FLIP4 call itself, isolated from the
             * wait mechanisms above -- tegra_dc_ext_flip() (dev.c) does
             * tegra_dc_ext_pin_windows() (dma_buf_get + attach + map)
             * SYNCHRONOUSLY, in this calling thread, before it ever queues
             * the deferred kthread work. That's a real candidate for a
             * fixed per-call cost that no amount of wait-side precision
             * could avoid, and it's never been measured in isolation
             * before now (the reuse-gap diagnostic is dominated by GPU
             * copy/fence time and would hide anything on this scale). */
            struct timespec _f4_t0; clock_gettime(CLOCK_MONOTONIC, &_f4_t0);
            int _f4_ret = ioctl(sc->flip_dc_fd, TEGRA_DC_EXT_FLIP4, &flip);
            struct timespec _f4_t1; clock_gettime(CLOCK_MONOTONIC, &_f4_t1);
            static int _f4_log_count = 0;
            if (_f4_log_count < 300) {
                double _f4_ms = (_f4_t1.tv_sec - _f4_t0.tv_sec) * 1000.0 +
                                 (_f4_t1.tv_nsec - _f4_t0.tv_nsec) / 1e6;
                LOG_DBG("FLIP4 call itself took=%.3fms ret=%d", _f4_ms, _f4_ret);
                _f4_log_count++;
            }
            if (_f4_ret < 0)
                LOG_WARN("FLIP4 failed: %m");

            /* tegra_dc_ioctl() (dev.c) uses post_syncpt_fd as an OUTPUT
             * slot, not just input: with no explicit user_data syncpt
             * request (we send none), it creates a brand new post-flip
             * sync fence fd EVERY call and writes it back here, regardless
             * of what we passed in. We don't consume post-flip fences (our
             * own Vulkan-side fencing already gates reuse), so leaving
             * this unread leaks one fd per flip -- confirmed empirically
             * 2026-08-16 (open fd count climbing ~60/s, matching the flip
             * rate exactly) and matches the reported symptom: once the
             * process hits RLIMIT_NOFILE, the kernel's own internal fence
             * creation starts failing ("Failed creating fence err:-24" ==
             * -EMFILE), and tearing follows -- losing whatever ordering
             * that fence was providing. Must close it every call. */
            if (flip.post_syncpt_fd >= 0)
                close(flip.post_syncpt_fd);
            } /* !sc->flip_hidden */

            /* Default (VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP unset or 1) SGI vblank
               wait -- see the wait_after_flip comment above for why this
               is the default as of 2026-08-18 and the "Wait for vblank
               HERE, right before FLIP4" comment further up (the
               VK_TEGRA_DC_PRESENT_WAIT_AFTER_FLIP=0 path) for the more conservative
               alternative ordering. Runs unconditionally, including while
               hidden -- see the comment on the flip_hidden check above. */
            if (wait_after_flip &&
                sc->glXWaitVideoSyncSGI && sc->present_mode != VK_PRESENT_MODE_IMMEDIATE_KHR) {
                unsigned int count = 0;
                if (sc->glXGetVideoSyncSGI(&count) == 0)
                    sc->glXWaitVideoSyncSGI(2, (count + 1) & 1, &count);
                else
                    sc->glXWaitVideoSyncSGI(2, 0, &count);
            }
        }

        /* Mark slot free AFTER the present completes. This is the
           backpressure point: while worker_pending is true, any caller in
           worker_post blocks. */
        pthread_mutex_lock(&sc->worker_lock);
        sc->worker_pending = false;
        pthread_cond_broadcast(&sc->worker_cv_done);
        pthread_mutex_unlock(&sc->worker_lock);
    }

    if (sc->flip_dc_fd >= 0) close(sc->flip_dc_fd);

    glXMakeCurrent(sc->worker_dpy, None, NULL);
    XCloseDisplay(sc->worker_dpy);
    sc->worker_dpy = NULL;

    pthread_mutex_lock(&sc->worker_lock);
    sc->worker_running = false;
    pthread_cond_broadcast(&sc->worker_cv_done);
    pthread_mutex_unlock(&sc->worker_lock);
    return NULL;
}

/* Post an image index to the worker's pending slot.

   Behavior depends on the swapchain's present mode:

   - FIFO / FIFO_RELAXED (the default): blocks the caller if the slot is
     full. This is what gives us natural backpressure — the app's render
     loop is paced by the worker's swap rate. The function returns
     UINT32_MAX in *displaced_idx.

   - MAILBOX: replaces the slot contents without blocking. If the slot
     was already occupied, the previously-pending image index is
     returned via *displaced_idx so the caller can do the bookkeeping
     needed for a dropped frame (consume the dropped image's
     vk_render_done semaphore, signal its gl_sample_done so the next
     Acquire on it doesn't block). If the slot was empty, returns
     UINT32_MAX in *displaced_idx.

*/
static void worker_post(Swapchain *sc, uint32_t idx, uint32_t *displaced_idx) {
    bool is_mailbox = (sc->present_mode == VK_PRESENT_MODE_MAILBOX_KHR);
    uint32_t displaced = UINT32_MAX;

    pthread_mutex_lock(&sc->worker_lock);

    if (!is_mailbox) {
        /* FIFO path: block until slot is free. */
        while (sc->worker_pending && sc->worker_running)
            pthread_cond_wait(&sc->worker_cv_done, &sc->worker_lock);
    } else if (sc->worker_pending_sem_live) {
        /* MAILBOX path: a previous present hasn't had its semaphores
           consumed by the worker yet. Replace it; the caller will handle
           the displaced image's semaphore cleanup. If worker_pending is
           true but worker_pending_sem_live is false, the worker already
           waited vk_render_done / signalled gl_sample_done for that slot
           itself (it's just still mid-FLIP4/vsync for the rest of the
           frame) -- treating that as displaceable here would double-signal
           gl_sample_done. See worker_pending_sem_live's declaration. */
        displaced = sc->worker_pending_idx;
    }

    if (!sc->worker_running) {
        pthread_mutex_unlock(&sc->worker_lock);
        if (displaced_idx) *displaced_idx = UINT32_MAX;
        return;
    }
    sc->worker_pending = true;
    sc->worker_pending_idx = idx;
    sc->worker_pending_sem_live = true;
    pthread_cond_signal(&sc->worker_cv_pending);
    pthread_mutex_unlock(&sc->worker_lock);

    TRACE_SYNC("worker_post idx=%u displaced=%d mailbox=%d", idx,
               displaced == UINT32_MAX ? -1 : (int)displaced, (int)is_mailbox);

    if (displaced_idx) *displaced_idx = displaced;
}

/* Tell the worker to exit and join the thread. */
static void worker_shutdown(Swapchain *sc) {
    pthread_mutex_lock(&sc->worker_lock);
    if (!sc->worker_running) { pthread_mutex_unlock(&sc->worker_lock); return; }
    sc->worker_quit = true;
    pthread_cond_broadcast(&sc->worker_cv_pending);
    pthread_mutex_unlock(&sc->worker_lock);
    pthread_join(sc->worker, NULL);
}

/* Resolve GL extension entrypoints. Must be called with the GLX context current. */
/* Resolves only what's actually used: GLX_SGI_video_sync, called from
 * worker_thread_main purely for vblank timing (see FLIP_TEST notes at the
 * top of this file). Nothing else needs resolving -- there's no GL
 * rendering or cross-API import anywhere in this design. Hard-fail if
 * unavailable: without it there's no vsync pacing at all (the worker
 * would free-run at whatever rate the copy+FLIP4 ioctl completes, ~124fps
 * observed), which defeats the point of this prototype. */
static bool resolve_gl_funcs(Swapchain *sc) {
    /* The functions take/return plain C int and unsigned int, so no
       GLX-headers typedefs needed; the casts to a local function-pointer
       type spell out the signatures. */
    sc->glXGetVideoSyncSGI  =
        (int (*)(unsigned *))         glXGetProcAddressARB((const GLubyte*)"glXGetVideoSyncSGI");
    sc->glXWaitVideoSyncSGI =
        (int (*)(int, int, unsigned*))glXGetProcAddressARB((const GLubyte*)"glXWaitVideoSyncSGI");
    if (!sc->glXGetVideoSyncSGI || !sc->glXWaitVideoSyncSGI) {
        LOG_ERR("GLX_SGI_video_sync not available -- no vsync pacing source");
        return false;
    }
    LOG_INFO("GLX_SGI_video_sync present; will sleep in glXWaitVideoSyncSGI between frames");

    /* "Presentation paused" text (see draw_hidden_text) is a nice-to-have,
       not core functionality -- unlike the SGI functions above, failing to
       resolve any of these logs a warning and leaves sc->text_ready false
       (checked before every use) rather than failing the whole swapchain. */
#define RESOLVE_GL(field, name) \
    sc->field = (__typeof__(sc->field))glXGetProcAddressARB((const GLubyte*)name)
    RESOLVE_GL(glCreateShader, "glCreateShader");
    RESOLVE_GL(glShaderSource, "glShaderSource");
    RESOLVE_GL(glCompileShader, "glCompileShader");
    RESOLVE_GL(glGetShaderiv, "glGetShaderiv");
    RESOLVE_GL(glGetShaderInfoLog, "glGetShaderInfoLog");
    RESOLVE_GL(glCreateProgram, "glCreateProgram");
    RESOLVE_GL(glAttachShader, "glAttachShader");
    RESOLVE_GL(glLinkProgram, "glLinkProgram");
    RESOLVE_GL(glGetProgramiv, "glGetProgramiv");
    RESOLVE_GL(glGetProgramInfoLog, "glGetProgramInfoLog");
    RESOLVE_GL(glUseProgram, "glUseProgram");
    RESOLVE_GL(glDeleteShader, "glDeleteShader");
    RESOLVE_GL(glGenVertexArrays, "glGenVertexArrays");
    RESOLVE_GL(glBindVertexArray, "glBindVertexArray");
    RESOLVE_GL(glGenBuffers, "glGenBuffers");
    RESOLVE_GL(glBindBuffer, "glBindBuffer");
    RESOLVE_GL(glBufferData, "glBufferData");
    RESOLVE_GL(glVertexAttribPointer, "glVertexAttribPointer");
    RESOLVE_GL(glEnableVertexAttribArray, "glEnableVertexAttribArray");
    RESOLVE_GL(glActiveTexture, "glActiveTexture");
    RESOLVE_GL(glGetUniformLocation, "glGetUniformLocation");
    RESOLVE_GL(glUniform1i, "glUniform1i");
    RESOLVE_GL(glXSwapBuffers, "glXSwapBuffers");
    RESOLVE_GL(glGenTextures, "glGenTextures");
    RESOLVE_GL(glBindTexture, "glBindTexture");
    RESOLVE_GL(glTexImage2D, "glTexImage2D");
    RESOLVE_GL(glTexParameteri, "glTexParameteri");
    RESOLVE_GL(glPixelStorei, "glPixelStorei");
    RESOLVE_GL(glClearColor, "glClearColor");
    RESOLVE_GL(glClear, "glClear");
    RESOLVE_GL(glDrawArrays, "glDrawArrays");
#undef RESOLVE_GL
    if (!sc->glCreateShader || !sc->glShaderSource || !sc->glCompileShader ||
        !sc->glGetShaderiv || !sc->glGetShaderInfoLog || !sc->glCreateProgram ||
        !sc->glAttachShader || !sc->glLinkProgram || !sc->glGetProgramiv ||
        !sc->glGetProgramInfoLog || !sc->glUseProgram || !sc->glDeleteShader ||
        !sc->glGenVertexArrays || !sc->glBindVertexArray || !sc->glGenBuffers ||
        !sc->glBindBuffer || !sc->glBufferData || !sc->glVertexAttribPointer ||
        !sc->glEnableVertexAttribArray || !sc->glActiveTexture ||
        !sc->glGetUniformLocation || !sc->glUniform1i || !sc->glGenTextures ||
        !sc->glBindTexture || !sc->glTexImage2D || !sc->glTexParameteri ||
        !sc->glPixelStorei || !sc->glClearColor || !sc->glClear || !sc->glDrawArrays ||
        !sc->glXSwapBuffers) {
        LOG_WARN("one or more GL text-rendering entry points unavailable -- "
                 "the hidden overlay will stay a plain color, no \"presentation "
                 "paused\" message");
    }
    return true;
}

/* ----------------------------------------------------------------------- */
/* "Presentation paused" placeholder text                                  */
/* ----------------------------------------------------------------------- */

/* The FLIP4 overlay bypasses X11 window stacking entirely (see README), so
 * the app's own X11 window has never had anything real drawn into it --
 * this design never calls glXSwapBuffers in the normal frame path at all,
 * only glXWaitVideoSyncSGI for timing (see the big comment on that field).
 * That leaves the window showing its plain XCreateWindow background_pixel
 * (0, i.e. solid black) whenever the FLIP4 overlay goes transparent
 * (minimized or alt-tabbed away -- see flip_hidden), which reads as "the
 * app crashed" rather than "still running, just not focused". This draws
 * a small message into sc->child_window instead, once per hidden
 * transition (draw_hidden_text is never called from the per-frame path),
 * using the same GLX context and window this design already keeps alive
 * purely for vblank timing -- no new window, no new context.
 *
 * A tiny hand-picked 5x7 dot-matrix bitmap font, not a general text
 * renderer: only the letters this file's own fixed status message
 * actually uses. A full ASCII table would be more reusable but this isn't
 * meant to become a general-purpose text feature -- extend the table if a
 * future message needs another letter. */
typedef struct { char c; uint8_t rows[7]; } Glyph5x7;
static const Glyph5x7 g_font5x7[] = {
    {'A', {0x0e,0x11,0x11,0x1f,0x11,0x11,0x11}},
    {'C', {0x0f,0x10,0x10,0x10,0x10,0x10,0x0f}},
    {'D', {0x1e,0x11,0x11,0x11,0x11,0x11,0x1e}},
    {'E', {0x1f,0x10,0x10,0x1e,0x10,0x10,0x1f}},
    {'I', {0x0e,0x04,0x04,0x04,0x04,0x04,0x0e}},
    {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}},
    {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1f}},
    {'M', {0x11,0x1b,0x15,0x15,0x11,0x11,0x11}},
    {'N', {0x11,0x19,0x15,0x15,0x13,0x11,0x11}},
    {'O', {0x0e,0x11,0x11,0x11,0x11,0x11,0x0e}},
    {'P', {0x1e,0x11,0x11,0x1e,0x10,0x10,0x10}},
    {'R', {0x1e,0x11,0x11,0x1e,0x14,0x12,0x11}},
    {'S', {0x0f,0x10,0x10,0x0e,0x01,0x01,0x1e}},
    {'T', {0x1f,0x04,0x04,0x04,0x04,0x04,0x04}},
    {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0e}},
    {' ', {0,0,0,0,0,0,0}},
};
#define FONT_GLYPH_COUNT ((int)(sizeof(g_font5x7) / sizeof(g_font5x7[0])))

static const Glyph5x7 *find_glyph(char c) {
    for (int i = 0; i < FONT_GLYPH_COUNT; i++)
        if (g_font5x7[i].c == c) return &g_font5x7[i];
    return NULL;
}

static const char *g_hidden_text_line1 = "PRESENTATION PAUSED";
static const char *g_hidden_text_line2 = "CLICK TO RESUME";

static const char *g_hidden_text_vs =
    "#version 330 core\n"
    "layout(location=0) in vec2 aPos;\n"
    "layout(location=1) in vec2 aUV;\n"
    "out vec2 vUV;\n"
    "void main() { gl_Position = vec4(aPos, 0.0, 1.0); vUV = aUV; }\n";
static const char *g_hidden_text_fs =
    "#version 330 core\n"
    "in vec2 vUV;\n"
    "out vec4 FragColor;\n"
    "uniform sampler2D uTex;\n"
    "void main() {\n"
    "    float a = texture(uTex, vUV).r;\n"
    "    if (a < 0.5) discard;\n"
    "    FragColor = vec4(1.0, 1.0, 1.0, 1.0);\n"
    "}\n";
/* Background quad: a plain, opaque texture sample, no discard -- reuses
   g_hidden_text_vs verbatim for its vertex stage (identical pos/uv
   passthrough), only the fragment stage differs from the text shader
   above. */
static const char *g_hidden_bg_fs =
    "#version 330 core\n"
    "in vec2 vUV;\n"
    "out vec4 FragColor;\n"
    "uniform sampler2D uTex;\n"
    "void main() { FragColor = vec4(texture(uTex, vUV).rgb, 1.0); }\n";

/* Compiles one shader stage, logging the info log on failure. Returns 0 on
   failure (matches glCreateShader's own "0 is invalid" convention). */
static GLuint compile_shader_stage(Swapchain *sc, GLenum stage, const char *src) {
    GLuint sh = sc->glCreateShader(stage);
    sc->glShaderSource(sh, 1, &src, NULL);
    sc->glCompileShader(sh);
    GLint ok = 0;
    sc->glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        sc->glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        LOG_WARN("hidden-text shader compile failed: %s", log);
        sc->glDeleteShader(sh);
        return 0;
    }
    return sh;
}

/* One-time setup: compile the shader program, build the font atlas texture
   (all glyphs side by side, GL_RED, one byte per pixel), and allocate a
   VAO/VBO sized for the longest of the two fixed message lines. Called
   once from layer_CreateSwapchainKHR right after resolve_gl_funcs
   succeeds, while the main thread still has sc->glctx current on
   sc->child_window -- these are server-side GL objects owned by the
   context, not the X connection, so the worker thread making the same
   context current on its own connection later sees them unchanged (same
   assumption this whole file already relies on for sc->glctx itself, see
   worker_thread_main's own comment on that). Never explicitly torn down:
   glXDestroyContext (called in every teardown path already) releases
   everything created against that context, GL/GLX's own guarantee. */
static bool setup_hidden_text(Swapchain *sc) {
    if (!sc->glCreateShader) return false; /* resolve_gl_funcs already warned */

    GLuint vs = compile_shader_stage(sc, GL_VERTEX_SHADER, g_hidden_text_vs);
    GLuint fs = vs ? compile_shader_stage(sc, GL_FRAGMENT_SHADER, g_hidden_text_fs) : 0;
    if (!vs || !fs) {
        if (vs) sc->glDeleteShader(vs);
        return false;
    }
    sc->text_prog = sc->glCreateProgram();
    sc->glAttachShader(sc->text_prog, vs);
    sc->glAttachShader(sc->text_prog, fs);
    sc->glLinkProgram(sc->text_prog);
    sc->glDeleteShader(vs);
    sc->glDeleteShader(fs);
    GLint linked = 0;
    sc->glGetProgramiv(sc->text_prog, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[512];
        sc->glGetProgramInfoLog(sc->text_prog, sizeof(log), NULL, log);
        LOG_WARN("hidden-text program link failed: %s", log);
        return false;
    }
    sc->text_tex_uniform = sc->glGetUniformLocation(sc->text_prog, "uTex");

    /* Atlas: one row of FONT_GLYPH_COUNT glyphs, 5x7 each, GL_RED/UNSIGNED_BYTE. */
    int atlas_w = FONT_GLYPH_COUNT * 5, atlas_h = 7;
    uint8_t *atlas = (uint8_t *)calloc((size_t)atlas_w * (size_t)atlas_h, 1);
    if (!atlas) return false;
    for (int g = 0; g < FONT_GLYPH_COUNT; g++) {
        for (int row = 0; row < 7; row++) {
            uint8_t bits = g_font5x7[g].rows[row];
            for (int col = 0; col < 5; col++) {
                if (bits & (1u << (4 - col)))
                    atlas[row * atlas_w + g * 5 + col] = 255;
            }
        }
    }
    sc->glGenTextures(1, &sc->text_tex);
    sc->glBindTexture(GL_TEXTURE_2D, sc->text_tex);
    sc->glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    sc->glTexImage2D(GL_TEXTURE_2D, 0, GL_RED, atlas_w, atlas_h, 0, GL_RED, GL_UNSIGNED_BYTE, atlas);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    free(atlas);

    /* VBO sized for the longer of the two lines, 6 vertices/char, 4 floats
       (x,y,u,v) per vertex -- draw_hidden_text re-fills it with
       glBufferData (not SubData) each hidden transition, since it's a
       rare event, not a per-frame cost, so there's no reason to bother
       with the extra bookkeeping SubData would need. */
    size_t max_chars = strlen(g_hidden_text_line1) > strlen(g_hidden_text_line2)
                        ? strlen(g_hidden_text_line1) : strlen(g_hidden_text_line2);
    sc->glGenVertexArrays(1, &sc->text_vao);
    sc->glGenBuffers(1, &sc->text_vbo);
    sc->glBindVertexArray(sc->text_vao);
    sc->glBindBuffer(GL_ARRAY_BUFFER, sc->text_vbo);
    sc->glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(max_chars * 6 * 4 * sizeof(float)),
                      NULL, GL_DYNAMIC_DRAW);
    sc->glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
    sc->glEnableVertexAttribArray(0);
    sc->glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)(2 * sizeof(float)));
    sc->glEnableVertexAttribArray(1);
    sc->glBindVertexArray(0);

    sc->text_ready = true;
    LOG_INFO("hidden-overlay placeholder text ready");
    return true;
}

/* Vulkan swapchain formats seen in practice on this platform are all
 * B8G8R8A8 or R8G8B8A8 variants (UNORM/SRGB -- the color space bit
 * doesn't change the in-memory byte order, which is all a raw GL upload
 * cares about). Maps sc->format to the matching GL_BGRA/GL_RGBA source
 * format for glTexImage2D; returns false for anything else so the caller
 * can skip the snapshot and fall back to the plain background color
 * (setup_hidden_text's -- draw_hidden_text degrades gracefully either
 * way) rather than upload garbage. Not attempting to be exhaustive: every
 * format actually observed in testing (vkgears, Chromium, dolphin-emu,
 * the Play emulator, DXVK) is one of these four. */
static bool vk_format_to_gl_readback(VkFormat fmt, GLenum *out_format) {
    switch (fmt) {
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
            *out_format = GL_BGRA;
            return true;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
            *out_format = GL_RGBA;
            return true;
        default:
            return false;
    }
}

/* One-time setup for the "last frame" background behind the placeholder
 * text (see capture_hidden_snapshot for the per-transition capture this
 * sets up for): a LINEAR, HOST_VISIBLE staging VkImage sized to
 * sc->extent that a one-shot vkCmdCopyImage detiles the app's current
 * OPTIMAL frame into (the same driver-handled OPTIMAL->LINEAR conversion
 * a copy command always does -- unlike a raw import, this needs no
 * knowledge of what OPTIMAL's opaque tiling actually is, sidestepping
 * the exact wall this whole project hit trying to feed OPTIMAL bytes to
 * anything else directly, see README's "Attempt 1"), a GL texture to
 * hold the result after CPU upload, and a second GL program (bg_prog)
 * that just samples it directly -- opaque, no alpha-discard, unlike the
 * text program above. Called once from layer_CreateSwapchainKHR right
 * after setup_hidden_text, same context-ownership reasoning as that
 * function's own comment. Best-effort: on any failure, leaves
 * snap_vk_ready false (checked before every capture attempt) rather than
 * failing the swapchain -- worst case, hidden transitions just keep the
 * plain background color instead of a real frame. */
static bool setup_hidden_snapshot(DevNode *dev, Swapchain *sc) {
    if (!sc->glCreateShader) return false;
    if (!vk_format_to_gl_readback(sc->format, &sc->snap_gl_format)) {
        LOG_WARN("hidden-snapshot: unhandled swapchain format %d, background "
                 "will stay a plain color", sc->format);
        return false;
    }

    GLuint vs = compile_shader_stage(sc, GL_VERTEX_SHADER, g_hidden_text_vs);
    GLuint fs = vs ? compile_shader_stage(sc, GL_FRAGMENT_SHADER, g_hidden_bg_fs) : 0;
    if (!vs || !fs) {
        if (vs) sc->glDeleteShader(vs);
        return false;
    }
    sc->bg_prog = sc->glCreateProgram();
    sc->glAttachShader(sc->bg_prog, vs);
    sc->glAttachShader(sc->bg_prog, fs);
    sc->glLinkProgram(sc->bg_prog);
    sc->glDeleteShader(vs);
    sc->glDeleteShader(fs);
    GLint linked = 0;
    sc->glGetProgramiv(sc->bg_prog, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[512];
        sc->glGetProgramInfoLog(sc->bg_prog, sizeof(log), NULL, log);
        LOG_WARN("hidden-snapshot program link failed: %s", log);
        return false;
    }
    sc->bg_tex_uniform = sc->glGetUniformLocation(sc->bg_prog, "uTex");

    /* Full-screen quad, NDC corners directly, no per-frame recompute
       needed (unlike the text VBO, this never changes). */
    float verts[6][4] = {
        { -1, -1, 0, 1 }, { 1, -1, 1, 1 }, { -1, 1, 0, 0 },
        { -1,  1, 0, 0 }, { 1, -1, 1, 1 }, {  1, 1, 1, 0 },
    };
    sc->glGenVertexArrays(1, &sc->bg_vao);
    sc->glGenBuffers(1, &sc->bg_vbo);
    sc->glBindVertexArray(sc->bg_vao);
    sc->glBindBuffer(GL_ARRAY_BUFFER, sc->bg_vbo);
    sc->glBufferData(GL_ARRAY_BUFFER, sizeof(verts), verts, GL_STATIC_DRAW);
    sc->glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
    sc->glEnableVertexAttribArray(0);
    sc->glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)(2 * sizeof(float)));
    sc->glEnableVertexAttribArray(1);
    sc->glBindVertexArray(0);

    sc->glGenTextures(1, &sc->snap_tex);
    sc->glBindTexture(GL_TEXTURE_2D, sc->snap_tex);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    sc->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    /* No glTexImage2D here -- deliberately left with no storage until the
       first real capture (see alloc_snap_image's comment for why its
       Vulkan-side counterpart is handled the same way). A texture object
       with parameters set but no image data uploaded costs no GPU memory. */

    DeviceDispatch *d = &dev->d;
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = sc->flip_cpool; /* reused, not a separate pool -- see the
        snap_cmdbuf field comment. Only ever touched from the worker thread,
        same as flip_cmdbuf, so no cross-thread pool-usage concern. */
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (alloc_cmdbuf(dev, &cbai, &sc->snap_cmdbuf) != VK_SUCCESS)
        return false;
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (d->CreateFence(dev->device, &fci, NULL, &sc->snap_fence) != VK_SUCCESS)
        return false;

    sc->snap_vk_ready = true;
    LOG_INFO("hidden-overlay background snapshot ready");
    return true;
}

/* Allocates sc->snap_image/snap_mem -- the LINEAR, HOST_VISIBLE +
 * HOST_COHERENT staging image capture_hidden_snapshot copies into and
 * reads back from -- fresh, right before each capture, instead of once
 * up front in setup_hidden_snapshot. A full-screen 4-byte/pixel image is
 * real memory (2560x1600 -> 16000KiB, confirmed via
 * /sys/kernel/debug/nvmap/iovmm/maps on this hardware -- exactly
 * width*height*4, no tiling padding, matching LINEAR tiling): keeping it
 * allocated for the swapchain's entire lifetime cost that much VRAM
 * permanently even for a run that's never actually minimized/backgrounded
 * once, i.e. most of them. capture_hidden_snapshot frees it again
 * immediately after uploading to sc->snap_tex, so the only time this
 * memory exists at all is the few milliseconds an actual hide transition
 * takes -- a real one-shot cost, same reasoning already applied to that
 * function's own vkDeviceWaitIdle. */
static bool alloc_snap_image(DevNode *dev, Swapchain *sc) {
    DeviceDispatch *d = &dev->d;
    VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = sc->format;
    ici.extent.width = sc->extent.width;
    ici.extent.height = sc->extent.height;
    ici.extent.depth = 1;
    ici.mipLevels = 1; ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_LINEAR;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (d->CreateImage(dev->device, &ici, NULL, &sc->snap_image) != VK_SUCCESS)
        return false;

    VkMemoryRequirements mreq;
    d->GetImageMemoryRequirements(dev->device, sc->snap_image, &mreq);
    int mt = find_memtype(&dev->memp, mreq.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) { d->DestroyImage(dev->device, sc->snap_image, NULL); sc->snap_image = VK_NULL_HANDLE; return false; }
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = mreq.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (d->AllocateMemory(dev->device, &mai, NULL, &sc->snap_mem) != VK_SUCCESS ||
        d->BindImageMemory(dev->device, sc->snap_image, sc->snap_mem, 0) != VK_SUCCESS) {
        if (sc->snap_mem) { d->FreeMemory(dev->device, sc->snap_mem, NULL); sc->snap_mem = VK_NULL_HANDLE; }
        d->DestroyImage(dev->device, sc->snap_image, NULL); sc->snap_image = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

/* Captures the app's current frame (pi->image, the SAME image the GOB
 * compute dispatch below reads from -- SHADER_READ_ONLY_OPTIMAL at this
 * point, per this layer's own barrier rewriting) into sc->snap_tex, for
 * draw_hidden_text to show as the background behind the placeholder
 * message instead of a plain color. Called once per visible->hidden
 * transition, right before draw_hidden_text -- never per-frame, so the
 * vkDeviceWaitIdle below (simplest correct way to know the copy and the
 * readback it gates are both complete before mapping) is a one-shot cost
 * at a UI transition moment, not a real-time concern; the app's own
 * rendering stalls for it too, but only for as long as this one copy
 * takes; using a plain DeviceWaitIdle instead of a dedicated fence/queue
 * dance is a deliberate simplification given how rarely this runs. Same
 * reasoning covers alloc_snap_image/DestroyImage/FreeMemory below,
 * bracketing this whole function -- see its own comment. Every exit path
 * past a successful alloc_snap_image frees snap_image/snap_mem again
 * before returning, success or not -- it must never be left allocated. */
static void capture_hidden_snapshot(DevNode *dev, Swapchain *sc, PerImage *pi) {
    if (!sc->snap_vk_ready) return;
    DeviceDispatch *d = &dev->d;
    if (!alloc_snap_image(dev, sc)) return;

    d->ResetFences(dev->device, 1, &sc->snap_fence);
    VkCommandBufferBeginInfo cbbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    d->BeginCommandBuffer(sc->snap_cmdbuf, &cbbi);

    VkImageMemoryBarrier barriers[2] = {0};
    barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barriers[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barriers[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barriers[0].image = pi->image;
    barriers[0].subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    barriers[1] = barriers[0];
    barriers[1].srcAccessMask = 0;
    barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED; /* discard: overwritten
        wholesale by the copy below every time, never read from first. */
    barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barriers[1].image = sc->snap_image;
    d->CmdPipelineBarrier(sc->snap_cmdbuf, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2, barriers);

    VkImageCopy region = {0};
    region.srcSubresource = (VkImageSubresourceLayers){ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.dstSubresource = region.srcSubresource;
    region.extent = (VkExtent3D){ sc->extent.width, sc->extent.height, 1 };
    d->CmdCopyImage(sc->snap_cmdbuf, pi->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    sc->snap_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    /* pi->image back to the layout every other use of it assumes; snap_image
       to GENERAL, the layout vkMapMemory reads are actually defined for. */
    barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barriers[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barriers[1].dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    d->CmdPipelineBarrier(sc->snap_cmdbuf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                          0, 0, NULL, 0, NULL, 2, barriers);
    d->EndCommandBuffer(sc->snap_cmdbuf);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1;
    si.pCommandBuffers = &sc->snap_cmdbuf;
    if (queue_submit_locked(dev, dev->graphics_queue, 1, &si, sc->snap_fence) != VK_SUCCESS)
        goto free_image;
    d->WaitForFences(dev->device, 1, &sc->snap_fence, VK_TRUE, UINT64_MAX);
    /* Belt-and-suspenders full stall -- see this function's own comment on
       why that's an acceptable one-shot cost here. Guarantees the copy is
       visible to the CPU even if HOST_COHERENT alone left any doubt. */
    d->DeviceWaitIdle(dev->device);

    VkImageSubresource sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
    VkSubresourceLayout layout;
    d->GetImageSubresourceLayout(dev->device, sc->snap_image, &sub, &layout);
    void *mapped = NULL;
    if (d->MapMemory(dev->device, sc->snap_mem, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS && mapped) {
        sc->glBindTexture(GL_TEXTURE_2D, sc->snap_tex);
        /* rowPitch is in bytes; GL_UNPACK_ROW_LENGTH wants texels. All
           formats vk_format_to_gl_readback accepts are 4 bytes/texel. */
        sc->glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)(layout.rowPitch / 4));
        sc->glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)sc->extent.width, (GLsizei)sc->extent.height,
                         0, sc->snap_gl_format, GL_UNSIGNED_BYTE, (const uint8_t *)mapped + layout.offset);
        sc->glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        d->UnmapMemory(dev->device, sc->snap_mem);
        sc->snap_tex_has_content = true;
    }

free_image:
    /* Unconditional: snap_image/snap_mem must never outlive this one
       capture, success or failure -- see alloc_snap_image's comment on
       why keeping it around longer than that defeats the whole point. */
    d->DestroyImage(dev->device, sc->snap_image, NULL);
    d->FreeMemory(dev->device, sc->snap_mem, NULL);
    sc->snap_image = VK_NULL_HANDLE;
    sc->snap_mem = VK_NULL_HANDLE;
}

/* Appends one line's worth of quads (6 vertices each, skipping spaces) to
   *out, returning the new vertex count. win_w/win_h are the CURRENT window
   size (re-read every call, not cached from setup time) so the message
   stays centered even if the window was resized while hidden. Layout math
   is plain pixel space (origin top-left, y-down) converted to NDC
   (origin center, y-up) per vertex -- see the comment block above
   g_hidden_text_vs for why no separate projection matrix/uniform is used:
   this is simple enough to bake directly into vertex positions instead. */
#define TEXT_SCALE 8 /* pixels per font-bitmap unit; each glyph cell is
                        5*TEXT_SCALE x 7*TEXT_SCALE pixels on screen */
static int append_text_line(float *out, int out_count, const char *line,
                             int win_w, int win_h, float center_y_px) {
    int char_w = 5 * TEXT_SCALE, char_h = 7 * TEXT_SCALE, spacing = TEXT_SCALE;
    int len = (int)strlen(line);
    int total_w = len * char_w + (len - 1) * spacing;
    float x0 = ((float)win_w - (float)total_w) / 2.0f;
    float y0 = center_y_px - (float)char_h / 2.0f;
    float atlas_w = (float)(FONT_GLYPH_COUNT * 5);

    for (int i = 0; i < len; i++) {
        float cx0 = x0 + i * (char_w + spacing);
        float cx1 = cx0 + char_w;
        float cy0 = y0, cy1 = y0 + char_h;
        char ch = line[i];
        if (ch != ' ') {
            const Glyph5x7 *gl = find_glyph(ch);
            if (gl) {
                int glyph_idx = (int)(gl - g_font5x7);
                float u0 = (glyph_idx * 5) / atlas_w;
                float u1 = ((glyph_idx + 1) * 5) / atlas_w;
                float nx0 = (cx0 / win_w) * 2.0f - 1.0f;
                float nx1 = (cx1 / win_w) * 2.0f - 1.0f;
                float ny0 = 1.0f - (cy0 / win_h) * 2.0f; /* top edge */
                float ny1 = 1.0f - (cy1 / win_h) * 2.0f; /* bottom edge */
                float verts[6][4] = {
                    { nx0, ny0, u0, 0.0f }, { nx0, ny1, u0, 1.0f }, { nx1, ny0, u1, 0.0f },
                    { nx1, ny0, u1, 0.0f }, { nx0, ny1, u0, 1.0f }, { nx1, ny1, u1, 1.0f },
                };
                for (int v = 0; v < 6; v++) {
                    out[out_count * 4 + 0] = verts[v][0];
                    out[out_count * 4 + 1] = verts[v][1];
                    out[out_count * 4 + 2] = verts[v][2];
                    out[out_count * 4 + 3] = verts[v][3];
                    out_count++;
                }
            }
        }
    }
    return out_count;
}

/* Draws the "presentation paused / click to resume" message into
   sc->child_window and presents it with a one-shot glXSwapBuffers. Called
   exactly once per visible->hidden transition (see the flip_hidden check
   in worker_thread_main) -- never per-frame, so this doesn't reintroduce
   the glXSwapBuffers-is-a-spin-loop cost the big comment on
   glXWaitVideoSyncSGI warns about for continuous use; a single one-shot
   swap is cheap regardless. Assumes sc->glctx is already current on
   sc->child_window via sc->worker_dpy, true throughout worker_thread_main. */
static void draw_hidden_text(Swapchain *sc, int win_w, int win_h) {
    if (!sc->text_ready || win_w <= 0 || win_h <= 0) return;

    size_t max_chars = strlen(g_hidden_text_line1) > strlen(g_hidden_text_line2)
                        ? strlen(g_hidden_text_line1) : strlen(g_hidden_text_line2);
    float *verts = (float *)malloc(max_chars * 2 * 6 * 4 * sizeof(float));
    if (!verts) return;

    int line_h = 7 * TEXT_SCALE, line_gap = 2 * TEXT_SCALE;
    float block_h = (float)(2 * line_h + line_gap);
    float line1_center_y = ((float)win_h - block_h) / 2.0f + line_h / 2.0f;
    float line2_center_y = line1_center_y + line_h + line_gap;

    int count = append_text_line(verts, 0, g_hidden_text_line1, win_w, win_h, line1_center_y);
    count = append_text_line(verts, count, g_hidden_text_line2, win_w, win_h, line2_center_y);

    sc->glClearColor(0.08f, 0.08f, 0.12f, 1.0f);
    sc->glClear(GL_COLOR_BUFFER_BIT);

    /* Background: the app's last captured frame if capture_hidden_snapshot
       has ever produced one, otherwise the plain clear color above just
       shows through unobscured -- same graceful-degradation shape as
       text_ready itself. Drawn before the text below, plain painter's-
       algorithm order (no depth test anywhere in this pipeline). */
    if (sc->snap_tex_has_content) {
        sc->glUseProgram(sc->bg_prog);
        sc->glActiveTexture(GL_TEXTURE0);
        sc->glBindTexture(GL_TEXTURE_2D, sc->snap_tex);
        sc->glUniform1i(sc->bg_tex_uniform, 0);
        sc->glBindVertexArray(sc->bg_vao);
        sc->glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    if (count > 0) {
        sc->glUseProgram(sc->text_prog);
        sc->glActiveTexture(GL_TEXTURE0);
        sc->glBindTexture(GL_TEXTURE_2D, sc->text_tex);
        sc->glUniform1i(sc->text_tex_uniform, 0);
        sc->glBindVertexArray(sc->text_vao);
        sc->glBindBuffer(GL_ARRAY_BUFFER, sc->text_vbo);
        sc->glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(count * 4 * sizeof(float)), verts, GL_DYNAMIC_DRAW);
        sc->glDrawArrays(GL_TRIANGLES, 0, count);
    }
    free(verts);

    sc->glXSwapBuffers(sc->worker_dpy, sc->child_window);
}

/* ----------------------------------------------------------------------- */
/* Per-image setup / teardown                                              */
/* ----------------------------------------------------------------------- */

static int find_memtype(const VkPhysicalDeviceMemoryProperties *p, uint32_t bits,
                        VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < p->memoryTypeCount; i++)
        if ((bits & (1u << i)) && (p->memoryTypes[i].propertyFlags & want) == want)
            return (int)i;
    return -1;
}

/* Creates the app-facing OPTIMAL-tiled image the app renders into. Not
 * externally exported -- nothing needs to import it cross-API or
 * cross-process; the GOB compute shader (worker_thread_main) reads it
 * directly within the same VkDevice via an imageLoad. */
static VkResult create_app_image(DevNode *dev, Swapchain *sc, PerImage *pi) {
    DeviceDispatch *d = &dev->d;

    VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = sc->format;
    ici.extent.width = sc->extent.width;
    ici.extent.height = sc->extent.height;
    ici.extent.depth = 1;
    ici.mipLevels = 1; ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    /* Honor whatever usage flags the app asked for on the swapchain, plus
       TRANSFER_SRC_BIT for our own vkCmdCopyImage read and COLOR_ATTACHMENT_BIT
       because the app renders into it. The OR is intentional — if the app
       already asked for SAMPLED or other flags, we keep them. Strip
       PRESENT_SRC-only flags that don't apply to our offscreen-allocated
       images.

       SAMPLED_BIT is mandatory, not optional: layer_CreateRenderPass(2)
       rewrites every attachment's PRESENT_SRC_KHR finalLayout to
       SHADER_READ_ONLY_OPTIMAL (see fix_layout) so our own worker can
       consume the app's rendered content afterward, and worker_thread_main
       assumes that layout unconditionally. Per spec
       (VUID-vkCmdBeginRenderPass-initialLayout-00897), an attachment with
       finalLayout SHADER_READ_ONLY_OPTIMAL requires the image to have been
       created with SAMPLED_BIT (or INPUT_ATTACHMENT_BIT) usage -- without
       it, using the image that way is undefined behavior. Only STORAGE_BIT
       was being conditionally added for the GOB_REAL compute-shader path;
       SAMPLED_BIT itself was never guaranteed unless the app happened to
       request it. Found via the Khronos validation layer (2026-08-17, Play
       emulator, which requests plain COLOR_ATTACHMENT_BIT with no SAMPLED)
       and matches a real VK_ERROR_DEVICE_LOST / nvgpu channel-timeout GPU
       hang on real hardware -- the Tegra driver's texture unit likely needs
       state (tiling/compression metadata) that's simply absent on an image
       never declared samplable. */
    ici.usage = sc->image_usage
              | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
              | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
              | VK_IMAGE_USAGE_SAMPLED_BIT
              | VK_IMAGE_USAGE_STORAGE_BIT; /* gob_swizzle.comp imageLoad */
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult r = d->CreateImage(dev->device, &ici, NULL, &pi->image);
    if (r != VK_SUCCESS) return r;

    VkMemoryRequirements mreq;
    d->GetImageMemoryRequirements(dev->device, pi->image, &mreq);

    int mt = find_memtype(&dev->memp, mreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) mt = find_memtype(&dev->memp, mreq.memoryTypeBits, 0);
    if (mt < 0) { d->DestroyImage(dev->device, pi->image, NULL); pi->image = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_DEVICE_MEMORY; }

    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.allocationSize = mreq.size; mai.memoryTypeIndex = (uint32_t)mt;

    r = d->AllocateMemory(dev->device, &mai, NULL, &pi->memory);
    if (r != VK_SUCCESS) goto fail_img;
    r = d->BindImageMemory(dev->device, pi->image, pi->memory, 0);
    if (r != VK_SUCCESS) goto fail_mem;

    return VK_SUCCESS;

fail_mem:
    d->FreeMemory(dev->device, pi->memory, NULL); pi->memory = VK_NULL_HANDLE;
fail_img:
    d->DestroyImage(dev->device, pi->image, NULL); pi->image = VK_NULL_HANDLE;
    return r;
}

/* Command buffer + fence for the worker's per-frame wait-on-vk_render_done /
   signal-gl_sample_done submission (see worker_thread_main), used alongside
   the GOB compute dispatch. */
static bool create_flip_sync_only(DevNode *dev, Swapchain *sc, PerImage *pi) {
    DeviceDispatch *d = &dev->d;
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = sc->flip_cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (alloc_cmdbuf(dev, &cbai, &pi->flip_cmdbuf) != VK_SUCCESS)
        return false;
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (d->CreateFence(dev->device, &fci, NULL, &pi->flip_fence) != VK_SUCCESS)
        return false;
    return true;
}

/* FLIP_TEST: plain (non-exported) VkSemaphores. The original project
 * exports these as OPAQUE_FD to import into GL for cross-API waits/signals;
 * this prototype stays entirely in Vulkan (see worker_thread_main), so
 * there's nothing to export -- vk_render_done/gl_sample_done are used
 * directly as ordinary submit-time wait/signal semaphores. */
static VkResult create_exportable_semaphores(DevNode *dev, PerImage *pi) {
    DeviceDispatch *d = &dev->d;
    VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    VkResult r;
    r = d->CreateSemaphore(dev->device, &sci, NULL, &pi->vk_render_done);
    if (r != VK_SUCCESS) return r;
    r = d->CreateSemaphore(dev->device, &sci, NULL, &pi->gl_sample_done);
    if (r != VK_SUCCESS) goto fail_a;

    /* Per-image acquire fence — used to block Acquire on CPU side until
       the worker has actually finished with this image (which is when
       gl_sample_done gets re-signaled, by the copy command buffer's own
       pSignalSemaphores in worker_thread_main).
       Start signaled so the first NIMG acquires don't block. */
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    r = d->CreateFence(dev->device, &fci, NULL, &pi->acquire_fence);
    if (r != VK_SUCCESS) goto fail_b;

    return VK_SUCCESS;

fail_b:
    d->DestroySemaphore(dev->device, pi->gl_sample_done, NULL); pi->gl_sample_done = VK_NULL_HANDLE;
fail_a:
    d->DestroySemaphore(dev->device, pi->vk_render_done, NULL); pi->vk_render_done = VK_NULL_HANDLE;
    return r;
}

/* Shared compute pipeline (one set for the whole swapchain) that applies
 * gob_swizzle.comp -- the verified GOB block-linear
 * transform -- to convert each frame's rendered OPTIMAL image into a real
 * block-linear byte buffer FLIP4 can present directly. Binding 0: storage
 * image (source, app's rendered content). Binding 1: storage buffer
 * (destination, block-linear layout). Push constants: width/height/
 * blockHeightLog2/gobsWide (must match gob_swizzle.comp's PC struct
 * exactly -- 4x uint32, no padding). */
static bool create_gob_pipeline(DevNode *dev, Swapchain *sc) {
    DeviceDispatch *d = &dev->d;

    VkDescriptorSetLayoutBinding bindings[2] = {0};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    if (d->CreateDescriptorSetLayout(dev->device, &dslci, NULL, &sc->gob_dsl) != VK_SUCCESS)
        return false;

    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 16; /* 4x uint32: width, height, blockHeightLog2, gobsWide */

    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &sc->gob_dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (d->CreatePipelineLayout(dev->device, &plci, NULL, &sc->gob_pipeline_layout) != VK_SUCCESS)
        return false;

    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = sizeof(gob_swizzle_spv);
    smci.pCode = gob_swizzle_spv;
    VkShaderModule shader;
    if (d->CreateShaderModule(dev->device, &smci, NULL, &shader) != VK_SUCCESS)
        return false;

    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader;
    cpci.stage.pName = "main";
    cpci.layout = sc->gob_pipeline_layout;
    VkResult pr = d->CreateComputePipelines(dev->device, VK_NULL_HANDLE, 1, &cpci, NULL, &sc->gob_pipeline);
    d->DestroyShaderModule(dev->device, shader, NULL); /* not needed after pipeline creation */
    if (pr != VK_SUCCESS) return false;

    /* Sized to sc->image_count (the actual number of images this
     * swapchain has, already resolved by the time create_gob_pipeline
     * runs), not the fixed array-capacity cap -- no need to reserve
     * descriptors for image slots that don't exist. */
    VkDescriptorPoolSize sizes[2] = {0};
    sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sizes[0].descriptorCount = sc->image_count;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = sc->image_count;
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.maxSets = sc->image_count;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    if (d->CreateDescriptorPool(dev->device, &dpci, NULL, &sc->gob_dpool) != VK_SUCCESS)
        return false;

    return true;
}

/* Per-image destination buffer (the real block-linear target, exported for
 * FLIP4), source image view, and descriptor set. Sized generously (roughly
 * 1.25x the exact block-linear footprint) as a safety margin -- same
 * rationale as the earlier out-of-bounds-read fix, in case the true
 * footprint has rounding this formula doesn't yet account for. */
static bool create_gob_dest(DevNode *dev, Swapchain *sc, PerImage *pi) {
    DeviceDispatch *d = &dev->d;
    pi->gob_dst_fd = -1;

    /* Per-frame command buffer + fence (see create_flip_sync_only). */
    if (!create_flip_sync_only(dev, sc, pi))
        return false;

    uint32_t width = sc->extent.width, height = sc->extent.height;
    /* Round UP to a whole GOB-column (16px @ 4bpp), not down: a width not
       evenly divisible by 16 (e.g. vkcube's default 500, vs. gears'
       fullscreen 2560 which happens to be exactly 160 GOBs -- never
       exposed this before) otherwise leaves the last, partial GOB-column
       (here, 4 real pixels out of 16) writing past bytes_per_block's
       boundary into the *next* block's territory, corrupting it (found
       via vkcube + FLIP_TEST_GOB_PROBE=2 2026-08-16 -- visible as
       combing at the right edge plus a repeating sawtooth artifact at
       every block boundary). Rounding only OUR OWN gobs_wide up isn't
       enough by itself (tried 2026-08-16, made it worse) -- the DC derives
       its own internal gobs_wide from win.stride, so that must be told
       the same rounded-up value too, not the raw width*4 (see
       pi->gob_row_pitch below), or the two sides disagree about where
       each block starts. */
    uint32_t gobs_wide = (width * 4 + 63) / 64;
    long bhl2 = sc->gob_block_height_log2;
    VkDeviceSize gobs_per_block = (VkDeviceSize)1 << bhl2;
    VkDeviceSize rows_per_block = gobs_per_block * 8;
    VkDeviceSize num_blocks = (height + rows_per_block - 1) / rows_per_block; /* ceil */
    VkDeviceSize bytes_per_block = (VkDeviceSize)gobs_wide * gobs_per_block * 512;
    VkDeviceSize exact_size = num_blocks * bytes_per_block;
    VkDeviceSize alloc_size = exact_size + exact_size / 4; /* +25% safety margin */

    /* This buffer's memory is bound below with VK_EXTERNAL_MEMORY_HANDLE_
       TYPE_OPAQUE_FD_BIT (for GetMemoryFdKHR/FLIP4 export) -- the spec
       (VUID-vkBindBufferMemory-memory-02726) requires the buffer itself to
       declare a matching VkExternalMemoryBufferCreateInfo up front, or
       binding exportable memory to it is undefined behavior. Missing this
       was found via the Khronos validation layer (2026-08-17, Play
       emulator) after this exact gap caused VK_ERROR_DEVICE_LOST on real
       hardware a few seconds into rendering -- validation flagged it
       immediately even though llvmpipe and short-lived test apps never
       surfaced it. */
    VkExternalMemoryBufferCreateInfo embi = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO };
    embi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bci.pNext = &embi;
    bci.size = alloc_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (d->CreateBuffer(dev->device, &bci, NULL, &pi->gob_dst_buf) != VK_SUCCESS)
        return false;

    VkMemoryRequirements mreq;
    d->GetBufferMemoryRequirements(dev->device, pi->gob_dst_buf, &mreq);
    int mt = find_memtype(&dev->memp, mreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) mt = find_memtype(&dev->memp, mreq.memoryTypeBits, 0);
    if (mt < 0) goto fail_buf;

    /* Not dedicated: alloc_size deliberately exceeds the buffer's own
     * minimum requirement (safety margin above), which a dedicated
     * allocation would forbid (must equal mreq.size exactly per spec). */
    VkExportMemoryAllocateInfo eai = { VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
    eai.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    mai.pNext = &eai;
    mai.allocationSize = mreq.size > alloc_size ? mreq.size : alloc_size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (d->AllocateMemory(dev->device, &mai, NULL, &pi->gob_dst_mem) != VK_SUCCESS)
        goto fail_buf;
    if (d->BindBufferMemory(dev->device, pi->gob_dst_buf, pi->gob_dst_mem, 0) != VK_SUCCESS)
        goto fail_mem;

    VkMemoryGetFdInfoKHR gfi = { VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR };
    gfi.memory = pi->gob_dst_mem; gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    if (d->GetMemoryFdKHR(dev->device, &gfi, &pi->gob_dst_fd) != VK_SUCCESS || pi->gob_dst_fd < 0)
        goto fail_mem;

    VkImageViewCreateInfo ivci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    ivci.image = pi->image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = sc->format;
    ivci.subresourceRange = (VkImageSubresourceRange){ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (d->CreateImageView(dev->device, &ivci, NULL, &pi->gob_src_view) != VK_SUCCESS)
        goto fail_mem;

    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsai.descriptorPool = sc->gob_dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &sc->gob_dsl;
    if (d->AllocateDescriptorSets(dev->device, &dsai, &pi->gob_dset) != VK_SUCCESS)
        goto fail_view;

    VkDescriptorImageInfo dii = {0};
    dii.imageView = pi->gob_src_view;
    dii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorBufferInfo dbi = {0};
    dbi.buffer = pi->gob_dst_buf;
    dbi.offset = 0;
    dbi.range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet writes[2] = {0};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = pi->gob_dset;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[0].pImageInfo = &dii;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = pi->gob_dset;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &dbi;
    d->UpdateDescriptorSets(dev->device, 2, writes, 0, NULL);

    /* win.stride (set from this) must match the rounded-up gobs_wide used
       for our own block-stride addressing above, not the raw width*4 --
       see the gobs_wide comment. */
    pi->gob_row_pitch = (VkDeviceSize)gobs_wide * 64;
    return true;

fail_view:
    d->DestroyImageView(dev->device, pi->gob_src_view, NULL); pi->gob_src_view = VK_NULL_HANDLE;
fail_mem:
    if (pi->gob_dst_fd >= 0) { close(pi->gob_dst_fd); pi->gob_dst_fd = -1; }
    d->FreeMemory(dev->device, pi->gob_dst_mem, NULL); pi->gob_dst_mem = VK_NULL_HANDLE;
fail_buf:
    d->DestroyBuffer(dev->device, pi->gob_dst_buf, NULL); pi->gob_dst_buf = VK_NULL_HANDLE;
    return false;
}

/* Checks whether the window manager has the EWMH _NET_WM_STATE_FULLSCREEN
 * atom set on this window OR any of its ancestors, up to the root -- the
 * semantically correct signal for "this is genuinely exclusive fullscreen,"
 * as opposed to merely maximized (which sets
 * _NET_WM_STATE_MAXIMIZED_VERT/_HORZ instead, not this atom). Modern
 * WM-managed apps (SDL, GLFW, Qt, etc.) set this correctly when they
 * request real fullscreen. Combined with the exact CRTC-size/position
 * match in detect_dc_for_window below as a second, independent signal --
 * belt and suspenders against a maximized window that happens to size-
 * match its display exactly too (some WMs strip decorations on maximize,
 * making size alone ambiguous).
 *
 * Walking ancestors matters: confirmed 2026-08-18 (azahar/Citra, Qt-based)
 * that the window handed to vkCreateXlibSurfaceKHR can be a plain rendering
 * child of the actual WM-managed top-level, one level up in the X11 window
 * tree -- per EWMH, only that WM-managed top-level ever gets _NET_WM_STATE
 * set on it, never a rendering child, so checking `win` alone returned
 * false forever on that app even though `xprop` on the real top-level
 * showed _NET_WM_STATE_FULLSCREEN correctly set (verified directly, not a
 * timing race: the window was already resized to the exact display
 * resolution 1.5+ seconds earlier). Bounded to 8 levels, stopping at the
 * root, so a pathological window tree can't turn this into an unbounded
 * walk.
 *
 * Returns false (conservatively: not fullscreen) if no ancestor up to the
 * root has the atom set, e.g. no _NET_WM_STATE support at all (no WM
 * running, or an override-redirect window bypassing WM interaction
 * entirely) -- fails toward the native-WSI fallback rather than risking a
 * wrong occlusion/position guess. */
static bool is_wm_fullscreen(Display *dpy, Window win) {
    Atom state_atom = XInternAtom(dpy, "_NET_WM_STATE", True);
    Atom fs_atom = XInternAtom(dpy, "_NET_WM_STATE_FULLSCREEN", True);
    if (state_atom == None || fs_atom == None) return false;

    Window cur = win;
    for (int depth = 0; depth < 8; depth++) {
        Atom actual_type;
        int actual_format;
        unsigned long nitems, bytes_after;
        unsigned char *prop = NULL;
        if (XGetWindowProperty(dpy, cur, state_atom, 0, 1024, False, XA_ATOM,
                                &actual_type, &actual_format, &nitems, &bytes_after,
                                &prop) == Success && prop) {
            if (actual_type == XA_ATOM && actual_format == 32) {
                Atom *atoms = (Atom *)prop;
                for (unsigned long i = 0; i < nitems; i++) {
                    if (atoms[i] == fs_atom) { XFree(prop); return true; }
                }
            }
            XFree(prop);
        }
        Window root, parent; Window *children = NULL; unsigned int nchildren = 0;
        if (!XQueryTree(dpy, cur, &root, &parent, &children, &nchildren)) break;
        if (children) XFree(children);
        if (parent == 0 || parent == root) break; /* reached the root */
        cur = parent;
    }
    return false;
}

/* Per-frame counterpart to is_wm_fullscreen, for detecting alt-tab: is this
 * window (walking up to the WM-managed frame, same as is_wm_fullscreen)
 * currently the one holding input focus per EWMH _NET_WM_STATE_FOCUSED?
 * Used every frame by worker_thread_main to catch a fullscreen window
 * that's still mapped but no longer exclusively on screen (alt-tabbed away
 * from) -- is_wm_fullscreen alone can't see this, since the FULLSCREEN
 * state bit itself doesn't change on a focus switch, only FOCUSED does.
 *
 * Fails open (returns true, i.e. "assume focused, don't hide") whenever
 * the state can't actually be determined -- an unsupported/non-EWMH WM
 * should fall back to this layer's original behavior (always visible),
 * not a permanently-blanked overlay. That's only the "never found a
 * _NET_WM_STATE property anywhere in the ancestor chain" case; once a
 * property IS found (the same ancestor is_wm_fullscreen would have used),
 * it's treated as authoritative and its FOCUSED bit decides the answer,
 * even if that means returning false. */
static bool is_wm_focused(Display *dpy, Window win) {
    Atom state_atom = XInternAtom(dpy, "_NET_WM_STATE", True);
    Atom focused_atom = XInternAtom(dpy, "_NET_WM_STATE_FOCUSED", True);
    if (state_atom == None || focused_atom == None) return true;

    Window cur = win;
    for (int depth = 0; depth < 8; depth++) {
        Atom actual_type;
        int actual_format;
        unsigned long nitems, bytes_after;
        unsigned char *prop = NULL;
        if (XGetWindowProperty(dpy, cur, state_atom, 0, 1024, False, XA_ATOM,
                                &actual_type, &actual_format, &nitems, &bytes_after,
                                &prop) == Success && prop) {
            bool focused = false;
            if (actual_type == XA_ATOM && actual_format == 32) {
                Atom *atoms = (Atom *)prop;
                for (unsigned long i = 0; i < nitems; i++) {
                    if (atoms[i] == focused_atom) { focused = true; break; }
                }
            }
            XFree(prop);
            return focused;
        }
        Window root, parent; Window *children = NULL; unsigned int nchildren = 0;
        if (!XQueryTree(dpy, cur, &root, &parent, &children, &nchildren)) break;
        if (children) XFree(children);
        if (parent == 0 || parent == root) break; /* reached the root */
        cur = parent;
    }
    return true; /* never found the property -- fail open */
}

static void window_size(Surface *s, uint32_t *w, uint32_t *h); /* defined below */

/* Temporary debug aid: the fullscreen gate in CreateSwapchainKHR (size match
 * + is_wm_fullscreen) is evaluated exactly once, at swapchain-creation time
 * -- there is no retry if the WM hasn't finished applying fullscreen yet
 * (async _NET_WM_STATE + resize). To see whether that race is actually what
 * a given app is hitting, this polls the raw window state every 200ms for
 * 10 seconds starting at CreateXlibSurfaceKHR/CreateXcbSurfaceKHR (before
 * the app has necessarily even called CreateSwapchainKHR yet) and logs each
 * sample at LOG_INFO, independent of whatever CreateSwapchainKHR itself
 * decides. Captures dpy/window by value, not the Surface*, so it keeps
 * working even if the app destroys/recreates the surface mid-poll. */
/* Logs the raw _NET_WM_STATE atom list (by name, not just whether FULLSCREEN
 * is in it) for one window -- lets us see e.g. an empty/missing property
 * distinctly from one that's present but doesn't contain FULLSCREEN, or
 * catch a type/format mismatch is_wm_fullscreen() would otherwise silently
 * treat as "not fullscreen". */
static void log_window_wm_state(Display *dpy, Window win, const char *tag) {
    Atom state_atom = XInternAtom(dpy, "_NET_WM_STATE", True);
    if (state_atom == None) {
        LOG_INFO("FLIP_TEST DEBUG POLL: %s win=0x%lx _NET_WM_STATE atom not interned on server", tag, win);
        return;
    }
    Atom actual_type; int actual_format; unsigned long nitems, bytes_after;
    unsigned char *prop = NULL;
    int rc = XGetWindowProperty(dpy, win, state_atom, 0, 1024, False, XA_ATOM,
                                 &actual_type, &actual_format, &nitems, &bytes_after, &prop);
    if (rc != Success || !prop) {
        LOG_INFO("FLIP_TEST DEBUG POLL: %s win=0x%lx _NET_WM_STATE query failed rc=%d", tag, win, rc);
        return;
    }
    if (actual_type != XA_ATOM || actual_format != 32 || nitems == 0) {
        LOG_INFO("FLIP_TEST DEBUG POLL: %s win=0x%lx _NET_WM_STATE present but empty/unexpected "
                 "(type=%lu fmt=%d nitems=%lu)", tag, win, (unsigned long)actual_type, actual_format, nitems);
        XFree(prop);
        return;
    }
    Atom *atoms = (Atom *)prop;
    char buf[512]; int off = 0;
    for (unsigned long i = 0; i < nitems && off < (int)sizeof(buf) - 64; i++) {
        char *name = XGetAtomName ? XGetAtomName(dpy, atoms[i]) : NULL;
        int wrote = snprintf(buf + off, sizeof(buf) - off, "%s%s", i ? "," : "", name ? name : "?");
        if (wrote > 0) off += wrote;
        if (name) XFree(name);
    }
    LOG_INFO("FLIP_TEST DEBUG POLL: %s win=0x%lx _NET_WM_STATE(%lu)=[%s]", tag, win, nitems, buf);
    XFree(prop);
}

/* Walks the window's ancestor chain up to the root via XQueryTree, logging
 * _NET_WM_STATE at each level. Some toolkits (SDL/GLFW in some setups, WM
 * reparenting of decorated windows) put the Vulkan-surface window and the
 * actual WM-managed top-level with EWMH state on it at different levels of
 * this chain -- if is_wm_fullscreen() is reading the wrong one, this makes
 * that visible directly instead of guessing. Runs once, not every poll
 * iteration, to keep the log readable. */
static void log_ancestor_wm_state_chain(Display *dpy, Window win) {
    Window cur = win;
    for (int depth = 0; depth < 16; depth++) {
        char tag[32];
        snprintf(tag, sizeof(tag), "ancestor depth=%d", depth);
        log_window_wm_state(dpy, cur, tag);
        XWindowAttributes attrs;
        if (XGetWindowAttributes(dpy, cur, &attrs)) {
            LOG_INFO("FLIP_TEST DEBUG POLL: %s win=0x%lx override_redirect=%d map_state=%d",
                     tag, cur, attrs.override_redirect, attrs.map_state);
        }
        Window root, parent; Window *children = NULL; unsigned int nchildren = 0;
        if (!XQueryTree(dpy, cur, &root, &parent, &children, &nchildren)) {
            LOG_INFO("FLIP_TEST DEBUG POLL: XQueryTree failed at depth=%d win=0x%lx", depth, cur);
            break;
        }
        if (children) XFree(children);
        if (parent == 0 || parent == root) {
            LOG_INFO("FLIP_TEST DEBUG POLL: reached root (win=0x%lx parent=0x%lx root=0x%lx) at depth=%d",
                     cur, parent, root, depth);
            break;
        }
        cur = parent;
    }
}

/* Logs one size + wm_fullscreen sample, but ONLY when called -- unlike an
 * earlier version of this diagnostic, there is deliberately no background
 * thread here. A detached thread polling dpy/window for up to 10 real
 * seconds independently of the app has no way to know when the app closes
 * that Display (most apps don't call vkDestroySurfaceKHR on abrupt exit at
 * all, so there's no reliable hook to stop it on) -- confirmed 2026-08-18,
 * azahar: a SIGSEGV at process exit landed right where that thread would
 * still have been mid-poll, almost certainly a use-after-free on the Xlib
 * Display structure raced against the app's own shutdown. Safe alternative:
 * only ever touch dpy/window from a thread the APP itself just called us
 * on (GetPhysicalDeviceSurfaceCapabilitiesKHR, called from CreateSwapchainKHR
 * and, on most engines, from the app's own per-frame resize-detection
 * logic) -- by construction the app's Display is still alive at that
 * instant, since the app itself is actively using it right then. */
static void debug_log_fullscreen_sample(Surface *s) {
    double debug_window_ms = 10000.0;
    struct timespec now; clock_gettime(CLOCK_MONOTONIC, &now);
    double since_create_ms = (now.tv_sec - s->debug_create_time.tv_sec) * 1000.0 +
                              (now.tv_nsec - s->debug_create_time.tv_nsec) / 1e6;
    if (since_create_ms > debug_window_ms) return;
    double since_last_ms = (now.tv_sec - s->debug_last_log_time.tv_sec) * 1000.0 +
                            (now.tv_nsec - s->debug_last_log_time.tv_nsec) / 1e6;
    if (since_last_ms < 200.0) return;
    s->debug_last_log_time = now;
    uint32_t w = 0, h = 0;
    window_size(s, &w, &h);
    bool fs = is_wm_fullscreen(s->dpy, s->window);
    LOG_INFO("FLIP_TEST DEBUG POLL: t=%.0fms win=0x%lx size=%ux%u wm_fullscreen=%s",
             since_create_ms, s->window, w, h, fs ? "true" : "false");
}

/* Figure out which /dev/tegra_dc_N drives the monitor `win` is actually on,
 * via XRandR -- portable and driver-agnostic right up to the last step,
 * which needs a hardware-specific output-name -> DC-number mapping (no
 * public NVIDIA/tegra_dc ioctl or X11 property exposes this directly on
 * this driver; checked `xrandr --props` for a Tegra-specific property,
 * none exists). That mapping is fixed by this SoC's physical display
 * wiring (which connector goes to which DC), not something that changes
 * at runtime -- re-verify (add a case here) if this ever runs on
 * different hardware. Returns -1 (caller uses its own default) if
 * detection fails at any step, including an unrecognized output name. */
/* out_is_fullscreen, if non-NULL, is set to whether BOTH: (1) the window's
 * size exactly matches its best-matching CRTC's resolution (not just
 * "close", e.g. 98% area overlap), AND (2) the window manager has the
 * EWMH _NET_WM_STATE_FULLSCREEN atom set (see is_wm_fullscreen above).
 * Size alone isn't enough -- a maximized-but-still-a-regular-window can
 * cover nearly the whole display too, especially decoration-less/CSD
 * windows, and must NOT be treated as fullscreen here: unlike true
 * exclusive fullscreen it's still occludable by other windows, which a
 * raw hardware overlay plane can't respect. Requiring the WM's own
 * fullscreen flag too is the second, independent signal that actually
 * distinguishes the two cases. See the FULLSCREEN GATE
 * comment in layer_CreateSwapchainKHR for why this matters: it's not just
 * an occlusion nicety, TEGRA_DC_EXT_FLIP4's out_x/out_y are relative to
 * the target display's own origin, not the X11 root window's, so exactly
 * matching the CRTC's rect is also what makes out_x=out_y=0 correct. */
static int detect_dc_for_window(Display *dpy, Window win, bool *out_is_fullscreen) {
    if (out_is_fullscreen) *out_is_fullscreen = false;
    if (!XRRGetScreenResourcesCurrent || !XRRGetCrtcInfo ||
        !XRRGetOutputInfo || !XTranslateCoordinates) {
        LOG_WARN("libXrandr not available, cannot auto-detect DC");
        return -1;
    }
    Window root;
    int wx, wy; unsigned int ww, wh, wb, wd;
    if (!XGetGeometry(dpy, win, &root, &wx, &wy, &ww, &wh, &wb, &wd))
        return -1;
    int abs_x, abs_y;
    Window child;
    if (!XTranslateCoordinates(dpy, win, root, 0, 0, &abs_x, &abs_y, &child))
        return -1;

    XRRScreenResources *res = XRRGetScreenResourcesCurrent(dpy, root);
    if (!res) return -1;

    /* Find the active CRTC with the largest rectangle overlap against the
       window -- the standard portable way to determine "which monitor is
       this window mostly on" (handles the window spanning two monitors,
       or not being perfectly positioned, gracefully). */
    long best_overlap = -1;
    RRCrtc best_crtc = None;
    for (int i = 0; i < res->ncrtc; i++) {
        XRRCrtcInfo *ci = XRRGetCrtcInfo(dpy, res, res->crtcs[i]);
        if (!ci) continue;
        if (ci->width > 0 && ci->height > 0) {
            int ox1 = abs_x, oy1 = abs_y;
            int ox2 = abs_x + (int)ww, oy2 = abs_y + (int)wh;
            int cx1 = ci->x, cy1 = ci->y;
            int cx2 = ci->x + (int)ci->width, cy2 = ci->y + (int)ci->height;
            int ix1 = ox1 > cx1 ? ox1 : cx1, iy1 = oy1 > cy1 ? oy1 : cy1;
            int ix2 = ox2 < cx2 ? ox2 : cx2, iy2 = oy2 < cy2 ? oy2 : cy2;
            long overlap = (ix2 > ix1 && iy2 > iy1) ? (long)(ix2 - ix1) * (long)(iy2 - iy1) : 0;
            if (overlap > best_overlap) { best_overlap = overlap; best_crtc = res->crtcs[i]; }
        }
        XRRFreeCrtcInfo(ci);
    }

    int result = -1;
    if (best_crtc != None) {
        XRRCrtcInfo *ci = XRRGetCrtcInfo(dpy, res, best_crtc);
        if (ci && out_is_fullscreen) {
            bool size_match = ci->width > 0 && ci->height > 0 &&
                ww == ci->width && wh == ci->height &&
                abs_x == ci->x && abs_y == ci->y;
            *out_is_fullscreen = size_match && is_wm_fullscreen(dpy, win);
        }
        if (ci && ci->noutput > 0) {
            XRROutputInfo *oi = XRRGetOutputInfo(dpy, res, ci->outputs[0]);
            if (oi) {
                if (strcmp(oi->name, "DSI-0") == 0) result = 0;      /* internal panel */
                else if (strcmp(oi->name, "DP-0") == 0) result = 1;  /* external/dock */
                LOG_INFO("window is on output '%s' -> %s%s",
                         oi->name, result >= 0 ? "recognized" : "UNRECOGNIZED (add a case in detect_dc_for_window)",
                         (out_is_fullscreen && *out_is_fullscreen) ? ", fullscreen" : ", windowed");
                XRRFreeOutputInfo(oi);
            }
        }
        if (ci) XRRFreeCrtcInfo(ci);
    }
    XRRFreeScreenResources(res);
    return result;
}

/* Reports whether a swapchain for this surface will get the FLIP4
 * treatment or fall through to native passthrough WSI
 * (fallback_to_native_swapchain) -- whichever of those
 * layer_CreateSwapchainKHR's own gates (FULLSCREEN, IMMEDIATE MODE,
 * unsupported format, etc.) actually decided the last time a swapchain
 * was created for this surface.
 *
 * Surface capability/format/present-mode queries MUST answer with
 * whichever of those two the surface's CURRENT (or most recently alive)
 * swapchain actually took -- not unconditionally with this layer's own
 * synthetic values, and not with a fresh live re-check either. Confirmed
 * 2026-08-19: DXVK (Proton/box64, LEGO Star Wars: The Complete Saga) got
 * this layer's synthetic capabilities/formats/present-modes for a window
 * that (at that exact query moment, before the WM had caught up) wasn't
 * yet recognized as fullscreen, so CreateSwapchainKHR fell through to real
 * native WSI -- but the swapchain it then built was validated against
 * capabilities the real ICD never actually reported. The result was a
 * continuous ~20 recreates/second storm (self-consistency check failing
 * every single frame) and a blank white window -- confirmed absent
 * entirely without this layer loaded at all.
 *
 * A live re-check on every call (the first fix for the bug above) isn't
 * right either: window/display state can legitimately change between
 * when a swapchain was created and when the app later re-queries
 * capabilities against that SAME still-live swapchain (e.g. DXVK's own
 * ongoing staleness checks), and answering from a fresh poll at that
 * point would describe a hypothetical new swapchain instead of the real
 * one the app is still holding -- reproducing the identical class of bug
 * in the opposite direction. So the decision is cached on the Surface
 * (sc_decision_valid/sc_wants_flip4) at the exact moment
 * layer_CreateSwapchainKHR itself commits to one path or the other (see
 * the two writers: fallback_to_native_swapchain() and the FLIP4 success
 * path's `track_swapchain(sc)` call), and reused here until the next
 * CreateSwapchainKHR call for this surface overwrites it -- deliberately
 * left sticky across a DestroySwapchainKHR with nothing yet recreated in
 * its place, since a stale-but-plausible answer in that narrow gap is
 * harmless (nothing live to be inconsistent against) and a fresh live
 * poll there could just as easily be wrong by the time the next
 * swapchain actually gets created.
 *
 * Only before this surface's very first swapchain (sc_decision_valid ==
 * false) is there no prior decision to reuse, so this falls back to the
 * same live FULLSCREEN GATE check layer_CreateSwapchainKHR itself runs at
 * that same, first, moment -- guaranteed to agree since it's the same
 * window state observed at essentially the same instant.
 *
 * Whichever path applies, query functions forward to the real ICD (via
 * surf->icd_surface, never the raw wrapper handle -- see
 * fallback_to_native_swapchain's comment for why that specific mistake
 * previously caused a SIGSEGV) whenever native WSI is what's in play. */
static bool surface_wants_flip4(Surface *s) {
    if (s->sc_decision_valid) return s->sc_wants_flip4;
    bool flip_is_fullscreen = false;
    detect_dc_for_window(s->dpy, s->window, &flip_is_fullscreen);
    if (flip_is_fullscreen) return true;
    static int allow_windowed = -1;
    if (allow_windowed < 0) {
        const char *e = getenv("VK_TEGRA_DC_PRESENT_ALLOW_WINDOWED");
        allow_windowed = (e && atoi(e) != 0) ? 1 : 0;
    }
    return allow_windowed != 0;
}

static void destroy_perimage(DevNode *dev, Swapchain *sc, PerImage *pi) {
    DeviceDispatch *d = &dev->d;
    (void)sc; /* unused now that there's no GL-side per-image state */

    if (pi->vk_render_done) d->DestroySemaphore(dev->device, pi->vk_render_done, NULL);
    if (pi->gl_sample_done) d->DestroySemaphore(dev->device, pi->gl_sample_done, NULL);
    if (pi->acquire_fence)  d->DestroyFence    (dev->device, pi->acquire_fence, NULL);
    if (pi->image)          d->DestroyImage    (dev->device, pi->image, NULL);
    if (pi->memory)         d->FreeMemory      (dev->device, pi->memory, NULL);

    /* Per-frame command buffer/fence for the GOB compute dispatch. The
     * command buffer is freed implicitly when sc->flip_cpool is destroyed
     * (DestroySwapchainKHR), not here. */
    if (pi->flip_fence) d->DestroyFence(dev->device, pi->flip_fence, NULL);

    /* gob_dset is freed implicitly when sc->gob_dpool is destroyed
     * (DestroySwapchainKHR), not here. */
    if (pi->gob_src_view) d->DestroyImageView(dev->device, pi->gob_src_view, NULL);
    if (pi->gob_dst_buf)  d->DestroyBuffer   (dev->device, pi->gob_dst_buf, NULL);
    if (pi->gob_dst_mem)  d->FreeMemory      (dev->device, pi->gob_dst_mem, NULL);
    if (pi->gob_dst_fd >= 0) close(pi->gob_dst_fd);

    memset(pi, 0, sizeof(*pi));
    pi->gob_dst_fd = -1;
}

/* ----------------------------------------------------------------------- */
/* Surface hooks                                                           */
/* ----------------------------------------------------------------------- */

/* Registry of every window this process currently has a Vulkan surface
 * for -- not just whichever one is presenting via FLIP4. A plain global
 * (like g_swapchains below): each process gets its own copy of this .so's
 * data segment, so this is automatically scoped to one process -- e.g.
 * Chromium's single GPU process, which handles the main window AND every
 * popup's own Vulkan rendering, never anything from an unrelated process.
 *
 * Exists to answer "does some other real window need to be visible right
 * now", for worker_thread_main's per-frame hidden check, alongside (not
 * instead of) the map_state/is_wm_focused checks next to it. Confirmed
 * 2026-09-19: Chromium's right-click context menu and its omnibox
 * dropdown are both genuine separate top-level windows, each with their
 * own Vulkan surface created through THIS layer (CreateXcbSurfaceKHR logs
 * a new win= for each one) -- but only the omnibox case ever touches
 * _NET_WM_STATE_FOCUSED or _NET_ACTIVE_WINDOW on this WM (KWin); the
 * context menu, an override-redirect window the WM never manages at all,
 * touches neither, confirmed directly with `xprop -root _NET_ACTIVE_WINDOW`
 * bracketing the click -- identical before and during. So a check based
 * purely on WM focus/active-window state provably misses real popups.
 * This registry doesn't depend on the WM cooperating at all: every
 * surface this layer creates registers here regardless of what kind of
 * window it is, and the check below just asks whether any of them
 * (besides the one asking) is currently mapped.
 *
 * Known imprecision, accepted rather than solved here: this can't tell
 * "a popup belonging to the same app" apart from "a second, independent
 * top-level window of the same app" (e.g. a second Chromium browser
 * window) -- both are just "another mapped surface in this process" to
 * this check. Treating the second case like a popup (hide our overlay
 * while it's mapped) is a defensible default, not obviously wrong, so
 * this isn't chasing it further unless it proves to be a real problem. */
#define MAX_TRACKED_SURFACES 32
static Surface *g_surfaces[MAX_TRACKED_SURFACES];
static pthread_mutex_t g_surf_lock = PTHREAD_MUTEX_INITIALIZER;

static void register_surface(Surface *s) {
    pthread_mutex_lock(&g_surf_lock);
    for (int i = 0; i < MAX_TRACKED_SURFACES; i++)
        if (!g_surfaces[i]) { g_surfaces[i] = s; break; }
    pthread_mutex_unlock(&g_surf_lock);
}
static void unregister_surface(Surface *s) {
    pthread_mutex_lock(&g_surf_lock);
    for (int i = 0; i < MAX_TRACKED_SURFACES; i++)
        if (g_surfaces[i] == s) { g_surfaces[i] = NULL; break; }
    pthread_mutex_unlock(&g_surf_lock);
}
static bool other_mapped_surface_exists(Display *dpy, Window self_win) {
    Window candidates[MAX_TRACKED_SURFACES];
    int n = 0;
    pthread_mutex_lock(&g_surf_lock);
    for (int i = 0; i < MAX_TRACKED_SURFACES; i++) {
        Surface *s = g_surfaces[i];
        if (s && s->window != self_win) candidates[n++] = s->window;
    }
    pthread_mutex_unlock(&g_surf_lock);
    /* X11 round trips happen outside the lock -- g_surf_lock must never be
       held across one, or every other thread's register/unregister blocks
       for however long the server takes to answer. A surface destroyed
       concurrently between the snapshot above and the query below just
       means one stale lookup against an already-dead Window XID, which
       XGetWindowAttributes simply fails for (treated as "not mapped"),
       not a crash. dpy is the CALLER's own connection (worker_thread_main
       passes sc->worker_dpy) -- querying any window's attributes works
       over any connection to the same server regardless of which
       connection created that window, the same assumption this file
       already relies on elsewhere (e.g. worker_thread_main using
       sc->worker_dpy against sc->surf->window, a different connection's
       window). */
    for (int i = 0; i < n; i++) {
        XWindowAttributes wattr;
        if (XGetWindowAttributes(dpy, candidates[i], &wattr) &&
            wattr.map_state == IsViewable)
            return true;
    }
    return false;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateXlibSurfaceKHR(VkInstance instance,
                            const VkXlibSurfaceCreateInfoKHR *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkSurfaceKHR *pSurface) {
    {
        InstNode *in = inst_lookup(dispatch_key(instance));
        if (g_layer_disabled || (in && in->passthrough))
            return in->d.CreateXlibSurfaceKHR(instance, pCreateInfo, pAllocator, pSurface);
    }
    /* Surface query functions (GetPhysicalDeviceSurfaceCapabilitiesKHR etc.)
       call XGetGeometry and other X11 functions via g_libs.* pointers that
       are only populated by lib_load().  Those queries can arrive before
       CreateSwapchainKHR, so we must load the libraries here. */
    if (!lib_load()) {
        InstNode *in = inst_lookup(dispatch_key(instance));
        return in->d.CreateXlibSurfaceKHR(instance, pCreateInfo, pAllocator, pSurface);
    }
    Surface *s = calloc(1, sizeof(*s));
    if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->magic = SURFACE_MAGIC;
    s->kind = SURF_XLIB;
    s->dpy = pCreateInfo->dpy;
    s->window = pCreateInfo->window;
    s->owns_dpy = false;
    /* Create a real ICD VkSurfaceKHR for this window alongside our wrapper.
       Non-NVIDIA devices (e.g. llvmpipe) don't know about our Surface*
       pointer; CreateSwapchainKHR uses this handle when forwarding to them. */
    {
        InstNode *in = inst_lookup(dispatch_key(instance));
        if (in && in->d.CreateXlibSurfaceKHR &&
            in->d.CreateXlibSurfaceKHR(instance, pCreateInfo, NULL,
                                        &s->icd_surface) == VK_SUCCESS)
            s->icd_inst = instance;
    }
    *pSurface = (VkSurfaceKHR)(uintptr_t)s;
    register_surface(s);
    LOG_INFO("CreateXlibSurfaceKHR -> surface=%p dpy=%p win=0x%lx", s, s->dpy, s->window);
    clock_gettime(CLOCK_MONOTONIC, &s->debug_create_time);
    s->debug_last_log_time = s->debug_create_time;
    log_ancestor_wm_state_chain(s->dpy, s->window);
    return VK_SUCCESS;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateXcbSurfaceKHR(VkInstance instance,
                           const VkXcbSurfaceCreateInfoKHR *pCreateInfo,
                           const VkAllocationCallbacks *pAllocator,
                           VkSurfaceKHR *pSurface) {
    {
        InstNode *in = inst_lookup(dispatch_key(instance));
        if (g_layer_disabled || (in && in->passthrough))
            return in->d.CreateXcbSurfaceKHR(instance, pCreateInfo, pAllocator, pSurface);
    }
    /* XCB-only apps don't give us an Xlib Display*. We need one for GLX
       (GLX is Xlib-bound). Open our own Display* over the same X server.
       lib_load() is deferred to CreateSwapchain; XOpenDisplay is resolved
       there too, so for the XCB path we load it eagerly here. */
    if (!lib_load()) {
        InstNode *in = inst_lookup(dispatch_key(instance));
        return in->d.CreateXcbSurfaceKHR(instance, pCreateInfo, pAllocator, pSurface);
    }
    Surface *s = calloc(1, sizeof(*s));
    if (!s) return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->magic = SURFACE_MAGIC;
    s->kind = SURF_XCB;
    s->dpy = XOpenDisplay(NULL);
    if (!s->dpy) { free(s); return VK_ERROR_INITIALIZATION_FAILED; }
    s->owns_dpy = true;
    s->window = pCreateInfo->window;
    /* Create a real ICD VkSurfaceKHR alongside our wrapper for non-NVIDIA
       device passthrough (see comment in CreateXlibSurfaceKHR). */
    {
        InstNode *in = inst_lookup(dispatch_key(instance));
        if (in && in->d.CreateXcbSurfaceKHR &&
            in->d.CreateXcbSurfaceKHR(instance, pCreateInfo, NULL,
                                       &s->icd_surface) == VK_SUCCESS)
            s->icd_inst = instance;
    }
    *pSurface = (VkSurfaceKHR)(uintptr_t)s;
    register_surface(s);
    LOG_INFO("CreateXcbSurfaceKHR -> surface=%p dpy=%p (opened) win=0x%x",
             s, s->dpy, pCreateInfo->window);
    clock_gettime(CLOCK_MONOTONIC, &s->debug_create_time);
    s->debug_last_log_time = s->debug_create_time;
    log_ancestor_wm_state_chain(s->dpy, s->window);
    return VK_SUCCESS;
}

VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL
layer_DestroySurfaceKHR(VkInstance instance, VkSurfaceKHR surface,
                         const VkAllocationCallbacks *pAllocator) {
    if (!surface) return;
    Surface *s = as_surface(surface);
    InstNode *in = inst_lookup(dispatch_key(instance));
    if (!s) {  /* not ours — was created as passthrough */
        in->d.DestroySurfaceKHR(instance, surface, pAllocator);
        return;
    }
    if (s->icd_surface && in)
        in->d.DestroySurfaceKHR(s->icd_inst, s->icd_surface, NULL);
    unregister_surface(s);
    if (s->owns_dpy && s->dpy) XCloseDisplay(s->dpy);
    free(s);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice physicalDevice,
                                          uint32_t queueFamilyIndex,
                                          VkSurfaceKHR surface,
                                          VkBool32 *pSupported) {
    Surface *s = as_surface(surface);
    if (!s || !surface_wants_flip4(s)) {
        InstNode *in = inst_lookup(dispatch_key(physicalDevice));
        VkSurfaceKHR real = (s && s->icd_surface) ? s->icd_surface : surface;
        return in->d.GetPhysicalDeviceSurfaceSupportKHR(physicalDevice, queueFamilyIndex, real, pSupported);
    }
    /* Any graphics queue family supports our surface; we don't depend on
       Vulkan WSI presentation queues. */
    *pSupported = VK_TRUE;
    return VK_SUCCESS;
}

static void window_size(Surface *s, uint32_t *w, uint32_t *h) {
    Window root; int x, y; unsigned int ww, hh, b, dep;
    if (XGetGeometry(s->dpy, s->window, &root, &x, &y, &ww, &hh, &b, &dep)) {
        *w = ww; *h = hh;
    } else {
        *w = *h = 0;
    }
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                               VkSurfaceKHR surface,
                                               VkSurfaceCapabilitiesKHR *pCaps) {
    Surface *s = as_surface(surface);
    if (!s || !surface_wants_flip4(s)) {
        InstNode *in = inst_lookup(dispatch_key(physicalDevice));
        VkSurfaceKHR real = (s && s->icd_surface) ? s->icd_surface : surface;
        return in->d.GetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, real, pCaps);
    }
    uint32_t w = 0, h = 0; window_size(s, &w, &h);
    debug_log_fullscreen_sample(s);
    /* minImageCount/maxImageCount always come from the real driver -- this
     * layer has no synthetic policy value for either anymore (see the
     * MAX_SWAPCHAIN_IMAGES comment near the top of this file). If we
     * can't reach the real ICD's own answer, propagate that failure
     * rather than fabricate a number; there's no principled synthetic
     * value left to invent. */
    VkSurfaceCapabilitiesKHR real_caps = {0};
    InstNode *in = inst_lookup(dispatch_key(physicalDevice));
    if (!s->icd_surface || !in || !in->d.GetPhysicalDeviceSurfaceCapabilitiesKHR)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkResult real_r = in->d.GetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, s->icd_surface, &real_caps);
    if (real_r != VK_SUCCESS) return real_r;
    pCaps->minImageCount = real_caps.minImageCount;
    pCaps->maxImageCount = real_caps.maxImageCount;
    pCaps->currentExtent.width  = w ? w : 1;
    pCaps->currentExtent.height = h ? h : 1;
    pCaps->minImageExtent.width  = 1;
    pCaps->minImageExtent.height = 1;
    pCaps->maxImageExtent.width  = 16384;
    pCaps->maxImageExtent.height = 16384;
    pCaps->maxImageArrayLayers = 1;
    pCaps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->currentTransform    = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    pCaps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    /* Advertise everything common we can actually back. Apps will only use
       the bits they actually need, and we OR-include them in our image
       create. */
    pCaps->supportedUsageFlags =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
      | VK_IMAGE_USAGE_SAMPLED_BIT
      | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
      | VK_IMAGE_USAGE_TRANSFER_DST_BIT
      | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT
      | VK_IMAGE_USAGE_STORAGE_BIT;
    return VK_SUCCESS;
}

/* The formats to offer for a surface that gets the FLIP4 treatment: the BGRA8
 * and RGBA8 ones that this layer can show, but only those that the driver
 * offers for the surface as well.
 *
 * The app can replace its FLIP4 swapchain with one that goes to native WSI
 * (vsync turned off, window no longer fullscreen), and it chooses the format
 * for it while the FLIP4 one still answers the queries. NVIDIA's X11 WSI only
 * offers BGRA8, but takes an RGBA8 swapchain without an error and shows it with
 * red and blue swapped. Found 2026-12-29 with Bread & Fred (DXVK), after
 * turning vsync off in fullscreen. */
#define MAX_FLIP4_FORMATS 4
static uint32_t flip4_formats(VkPhysicalDevice physicalDevice, Surface *s,
                              VkSurfaceFormatKHR *out) {
    static const VkFormat ours[MAX_FLIP4_FORMATS] = {
        VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
        VK_FORMAT_B8G8R8A8_SRGB,  VK_FORMAT_R8G8B8A8_SRGB,
    };
    VkSurfaceFormatKHR native[64];
    uint32_t nn = sizeof(native) / sizeof(native[0]), n = 0;
    InstNode *in = inst_lookup(dispatch_key(physicalDevice));
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    if (in && s->icd_surface && in->d.GetPhysicalDeviceSurfaceFormatsKHR)
        r = in->d.GetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, s->icd_surface, &nn, native);
    if (r == VK_SUCCESS || r == VK_INCOMPLETE)
        for (uint32_t i = 0; i < MAX_FLIP4_FORMATS; i++)
            for (uint32_t j = 0; j < nn; j++)
                if (native[j].format == ours[i] &&
                    native[j].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                    out[n++] = native[j];
                    break;
                }
    if (!n) { /* no answer from the driver: what it is known to offer */
        out[n++] = (VkSurfaceFormatKHR){ VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
        out[n++] = (VkSurfaceFormatKHR){ VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
    }
    return n;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice physicalDevice,
                                          VkSurfaceKHR surface,
                                          uint32_t *pCount,
                                          VkSurfaceFormatKHR *pFormats) {
    Surface *s = as_surface(surface);
    if (!s || !surface_wants_flip4(s)) {
        InstNode *in = inst_lookup(dispatch_key(physicalDevice));
        VkSurfaceKHR real = (s && s->icd_surface) ? s->icd_surface : surface;
        return in->d.GetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, real, pCount, pFormats);
    }
    VkSurfaceFormatKHR formats[MAX_FLIP4_FORMATS];
    uint32_t avail = flip4_formats(physicalDevice, s, formats);
    if (!pFormats) { *pCount = avail; return VK_SUCCESS; }
    uint32_t n = *pCount < avail ? *pCount : avail;
    memcpy(pFormats, formats, n * sizeof(VkSurfaceFormatKHR));
    *pCount = n;
    return n == avail ? VK_SUCCESS : VK_INCOMPLETE;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice physicalDevice,
                                               VkSurfaceKHR surface,
                                               uint32_t *pCount,
                                               VkPresentModeKHR *pModes) {
    Surface *s = as_surface(surface);
    if (!s || !surface_wants_flip4(s)) {
        InstNode *in = inst_lookup(dispatch_key(physicalDevice));
        VkSurfaceKHR real = (s && s->icd_surface) ? s->icd_surface : surface;
        return in->d.GetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, real, pCount, pModes);
    }
    static const VkPresentModeKHR modes[] = {
        VK_PRESENT_MODE_FIFO_KHR,
        VK_PRESENT_MODE_FIFO_RELAXED_KHR,
        VK_PRESENT_MODE_IMMEDIATE_KHR,
    };
    uint32_t avail = sizeof(modes) / sizeof(modes[0]);
    if (!pModes) { *pCount = avail; return VK_SUCCESS; }
    uint32_t n = *pCount < avail ? *pCount : avail;
    memcpy(pModes, modes, n * sizeof(VkPresentModeKHR));
    *pCount = n;
    return n == avail ? VK_SUCCESS : VK_INCOMPLETE;
}

/* VK_KHR_get_surface_capabilities2 — the "2" variants take a chain-extensible
   input struct (VkPhysicalDeviceSurfaceInfo2KHR) and write into a chain-extensible
   output. For our purposes we just delegate to the v1 implementation for our
   managed surfaces; we ignore any unknown pNext extensions on either side.
   For non-managed surfaces we pass through to the underlying driver. */
VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceSurfaceCapabilities2KHR(VkPhysicalDevice physicalDevice,
                                                const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
                                                VkSurfaceCapabilities2KHR *pCaps) {
    if (!pSurfaceInfo || !pCaps) return VK_ERROR_VALIDATION_FAILED_EXT;
    Surface *s = as_surface(pSurfaceInfo->surface);
    InstNode *in = inst_lookup(dispatch_key(physicalDevice));
    if (!s) {
        if (in && in->d.GetPhysicalDeviceSurfaceCapabilities2KHR)
            return in->d.GetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, pSurfaceInfo, pCaps);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    /* Delegate to v1 for the core surfaceCapabilities. */
    return layer_GetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice,
                                                         pSurfaceInfo->surface,
                                                         &pCaps->surfaceCapabilities);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceSurfaceFormats2KHR(VkPhysicalDevice physicalDevice,
                                           const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
                                           uint32_t *pCount,
                                           VkSurfaceFormat2KHR *pFormats) {
    if (!pSurfaceInfo) return VK_ERROR_VALIDATION_FAILED_EXT;
    Surface *s = as_surface(pSurfaceInfo->surface);
    InstNode *in = inst_lookup(dispatch_key(physicalDevice));
    if (!s || !surface_wants_flip4(s)) {
        if (in && in->d.GetPhysicalDeviceSurfaceFormats2KHR) {
            VkPhysicalDeviceSurfaceInfo2KHR realInfo = *pSurfaceInfo;
            if (s && s->icd_surface) realInfo.surface = s->icd_surface;
            return in->d.GetPhysicalDeviceSurfaceFormats2KHR(physicalDevice, &realInfo, pCount, pFormats);
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    /* Get the v1 formats, then wrap each into a VkSurfaceFormat2KHR. */
    VkSurfaceFormatKHR formats[MAX_FLIP4_FORMATS];
    uint32_t avail = flip4_formats(physicalDevice, s, formats);
    if (!pFormats) { *pCount = avail; return VK_SUCCESS; }
    uint32_t n = *pCount < avail ? *pCount : avail;
    for (uint32_t i = 0; i < n; i++) {
        pFormats[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
        pFormats[i].pNext = NULL;
        pFormats[i].surfaceFormat = formats[i];
    }
    *pCount = n;
    return n == avail ? VK_SUCCESS : VK_INCOMPLETE;
}

/* The remaining functions that take a surface. The driver treats any handle as
   a pointer to its own object, so ours must never reach it: vulkaninfo 1.4
   crashed that way. */
static VkSurfaceKHR driver_surface(VkSurfaceKHR surface) {
    Surface *s = as_surface(surface);
    return s ? s->icd_surface : surface;   /* VK_NULL_HANDLE if it has none */
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceSurfaceCapabilities2EXT(VkPhysicalDevice physicalDevice,
                                                VkSurfaceKHR surface,
                                                VkSurfaceCapabilities2EXT *pCaps) {
    Surface *s = as_surface(surface);
    if (s && surface_wants_flip4(s)) {
        /* Same answer as the other variants, and no vblank counter. */
        VkSurfaceCapabilitiesKHR c;
        VkResult r = layer_GetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, &c);
        if (r != VK_SUCCESS) return r;
        pCaps->minImageCount           = c.minImageCount;
        pCaps->maxImageCount           = c.maxImageCount;
        pCaps->currentExtent           = c.currentExtent;
        pCaps->minImageExtent          = c.minImageExtent;
        pCaps->maxImageExtent          = c.maxImageExtent;
        pCaps->maxImageArrayLayers     = c.maxImageArrayLayers;
        pCaps->supportedTransforms     = c.supportedTransforms;
        pCaps->currentTransform        = c.currentTransform;
        pCaps->supportedCompositeAlpha = c.supportedCompositeAlpha;
        pCaps->supportedUsageFlags     = c.supportedUsageFlags;
        pCaps->supportedSurfaceCounters = 0;
        return VK_SUCCESS;
    }
    InstNode *in = inst_lookup(dispatch_key(physicalDevice));
    VkSurfaceKHR real = driver_surface(surface);
    if (!in || !in->d.GetPhysicalDeviceSurfaceCapabilities2EXT || !real)
        return VK_ERROR_INITIALIZATION_FAILED;
    return in->d.GetPhysicalDeviceSurfaceCapabilities2EXT(physicalDevice, real, pCaps);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDevicePresentRectanglesKHR(VkPhysicalDevice physicalDevice,
                                             VkSurfaceKHR surface,
                                             uint32_t *pCount, VkRect2D *pRects) {
    InstNode *in = inst_lookup(dispatch_key(physicalDevice));
    VkSurfaceKHR real = driver_surface(surface);
    if (!in || !in->d.GetPhysicalDevicePresentRectanglesKHR || !real)
        return VK_ERROR_INITIALIZATION_FAILED;
    return in->d.GetPhysicalDevicePresentRectanglesKHR(physicalDevice, real, pCount, pRects);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetDeviceGroupSurfacePresentModesKHR(VkDevice device, VkSurfaceKHR surface,
                                            VkDeviceGroupPresentModeFlagsKHR *pModes) {
    DevNode *dev = dev_lookup(dispatch_key(device));
    VkSurfaceKHR real = driver_surface(surface);
    PFN_vkGetDeviceGroupSurfacePresentModesKHR next = dev ?
        (PFN_vkGetDeviceGroupSurfacePresentModesKHR)
        dev->d.GetDeviceProcAddr(device, "vkGetDeviceGroupSurfacePresentModesKHR") : NULL;
    if (!next || !real) return VK_ERROR_INITIALIZATION_FAILED;
    return next(device, real, pModes);
}

/* ----------------------------------------------------------------------- */
/* Swapchain creation                                                      */
/* ----------------------------------------------------------------------- */

/* Every "soft fail, fall through to native WSI" path in
   layer_CreateSwapchainKHR needs this, not just dev->passthrough (which
   already did it correctly, see above): ci->surface may be OUR OWN fake
   Surface* wrapper handle (what layer_CreateXlibSurfaceKHR/
   layer_CreateXcbSurfaceKHR hand back to the app), not a real native
   surface. Forwarding ci unmodified hands the ICD a pointer to our own
   struct instead of a real surface object -- it dereferences that as if it
   were one and crashes (SIGSEGV, confirmed 2026-08-17 the first time a
   fallback path here became a COMMON case instead of a rare error path --
   see the FULLSCREEN GATE below). Swap in surf->icd_surface, the real ICD
   surface this layer always creates alongside its own wrapper, before
   forwarding. */
static VkResult fallback_to_native_swapchain(DevNode *dev, VkDevice device,
                                             const VkSwapchainCreateInfoKHR *ci,
                                             Surface *surf,
                                             const VkAllocationCallbacks *pAlloc,
                                             VkSwapchainKHR *pOut) {
    VkResult r;
    if (surf && surf->icd_surface) {
        VkSwapchainCreateInfoKHR modci = *ci;
        modci.surface = surf->icd_surface;
        r = dev->d.CreateSwapchainKHR(device, &modci, pAlloc, pOut);
    } else {
        r = dev->d.CreateSwapchainKHR(device, ci, pAlloc, pOut);
    }
    /* Record the decision for surface_wants_flip4() -- but only once a
       swapchain has actually been committed to this surface; a failed
       CreateSwapchainKHR here didn't produce one, so leave any prior
       decision (or the no-decision-yet default) alone. */
    if (surf && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)) {
        surf->sc_decision_valid = true;
        surf->sc_wants_flip4 = false;
    }
    return r;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateSwapchainKHR(VkDevice device,
                          const VkSwapchainCreateInfoKHR *ci,
                          const VkAllocationCallbacks *pAlloc,
                          VkSwapchainKHR *pOut) {
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;
    VkSwapchainCreateInfoKHR no_old_ci = *ci;

    /* FLIP_TEST: recreation (e.g. windowed -> fullscreen, a common trigger)
     * was never handled -- ci->oldSwapchain was silently ignored, leaving
     * its worker thread alive and its /dev/tegra_dc_N fd + hardware window
     * claim orphaned. A NEW swapchain then successfully claims the SAME
     * physical window via its OWN fd (GET_WINDOW doesn't prevent a second
     * claim from the same process), leaving two independent, actively-
     * flipping worker threads racing to present to one hardware window --
     * found 2026-08-16 via vkgears (which resizes windowed->fullscreen on
     * startup; gears/vkcube never recreate, so this never surfaced before).
     *
     * Only eagerly destroy oldSwapchain here when it's confirmed to be one
     * of OUR OWN fake FLIP4 structs (as_swapchain() != NULL) -- in that
     * case the real ICD never knew this handle existed, so fully
     * destroying it immediately (not merely "retiring" it, which is all
     * the Vulkan spec actually requires of a CreateSwapchainKHR call) is
     * exclusively our call to make and is what fixes the orphaned-thread
     * bug above.
     *
     * Previously this ran unconditionally, including when oldSwapchain is
     * a REAL native handle (from a windowed swapchain that fell through to
     * native WSI under the FULLSCREEN GATE below). That's a genuine
     * double-destroy: per spec, oldSwapchain is only retired by this call,
     * not implicitly destroyed -- the app still owns it and is expected to
     * call vkDestroySwapchainKHR on it itself afterward (confirmed via
     * logs: gears -vs does exactly that on every resize). Eagerly fully
     * destroying it ourselves, THEN also handing the same now-freed handle
     * unchanged to a real CreateSwapchainKHR call below (which itself also
     * consumes/retires oldSwapchain internally) crashed the driver --
     * found 2026-08-17 resizing gears -vs, a windowed app that (correctly,
     * per the FULLSCREEN GATE) uses the native-WSI fallback path, which
     * this bug never got exercised against before that gate existed. Not
     * touching a real handle here and leaving ci->oldSwapchain unchanged
     * for the eventual CreateSwapchainKHR call (fallback or passthrough)
     * to consume normally, exactly matches native Vulkan swapchain-
     * recreation semantics. */
    if (ci->oldSwapchain != VK_NULL_HANDLE && as_swapchain(ci->oldSwapchain)) {
        LOG_INFO("CreateSwapchainKHR: oldSwapchain=%p present, cleaning it up first", (void *)ci->oldSwapchain);
        layer_DestroySwapchainKHR(device, ci->oldSwapchain, pAlloc);
        /* The driver never knew this handle: it must not get it if the new
           swapchain goes to native WSI, it would crash. */
        no_old_ci.oldSwapchain = VK_NULL_HANDLE;
        ci = &no_old_ci;
    }

    Surface *surf = as_surface(ci->surface);

    /* Set when the DC device or hardware overlay window itself turns out to
     * be unavailable (already claimed by another process -- another
     * fullscreen app, most likely) rather than some other setup failure.
     * This is a distinct failure class from everything else in this
     * function: those are all soft, "fall through to native WSI, app still
     * runs with tearing" cases, but a second concurrently-fullscreen app
     * landing here has nowhere good to fall back to -- see the comment at
     * the bottom of this function (near the fail_perimg/fail_gl_setup
     * labels) for why this one hard-fails instead. Declared here, ahead of
     * every goto fail_perimg/fail_gl_setup site in this function (including
     * ones that fire before the DC device is even opened), so it's always
     * initialized by the time either label runs. */
    bool window_unavailable = false;

    /* Non-NVIDIA passthrough device: forward to the ICD using the real ICD
       surface handle stored in our Surface* wrapper.  The ICD does not know
       about our Surface* pointer and would fault or return an error if given
       it directly. */
    if (dev->passthrough) {
        VkSwapchainCreateInfoKHR modci = *ci;
        if (surf && surf->icd_surface)
            modci.surface = surf->icd_surface;
        PFN_vkCreateSwapchainKHR icd_fn = (PFN_vkCreateSwapchainKHR)
            dev->d.GetDeviceProcAddr(device, "vkCreateSwapchainKHR");
        if (!icd_fn) return VK_ERROR_INITIALIZATION_FAILED;
        VkResult r = icd_fn(device, &modci, pAlloc, pOut);
        /* Same decision-cache bookkeeping as fallback_to_native_swapchain()
           -- a passthrough device never takes the FLIP4 path either. */
        if (surf && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)) {
            surf->sc_decision_valid = true;
            surf->sc_wants_flip4 = false;
        }
        return r;
    }

    if (g_layer_disabled || dev->no_flip || !surf)
        return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);

    /* Lazy-load libX11, libGL, libGLX. We can't link these in at build time
       because doing so causes a recursive-mutex deadlock inside the Vulkan
       loader during vkCreateInstance — see the big block comment near the
       top of this file. CreateSwapchain is the first point we actually
       need them, and we're well past CreateInstance here, so no loader
       mutex is held. lib_load() is idempotent and thread-safe. */
    if (!lib_load()) {
        LOG_ERR("CreateSwapchainKHR: failed to load libGL/libX11; falling through");
        return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
    }

    /* FULLSCREEN GATE: only engage the FLIP4 present path for windows that
       genuinely cover their target display. TEGRA_DC_EXT_FLIP4 presents via
       a raw hardware overlay plane (see the FLIP_TEST banner comment near
       the top of this file) -- it composites on top of Xorg's own desktop
       plane unconditionally, ignoring X11 window stacking, so a windowed
       (non-fullscreen) app under this layer would (a) always draw on top of
       whatever else is visually stacked above it, breaking occlusion by
       other windows, and (b) show at the wrong position, since out_x/out_y
       below are relative to the target DISPLAY's own origin, not the X11
       root window's -- correct only when the window covers the display
       exactly (out_x=out_y=0 by definition, once that's confirmed). Rather
       than patch the position (easy) while leaving occlusion fundamentally
       broken (routing through Xorg's own compositing to fix that properly
       would reintroduce the tearing this whole layer exists to avoid --
       see README.md), windowed swapchains fall through to native
       passthrough WSI here, tearing exactly as they would without this
       layer at all. Every app tested so far (dolphin-emu, vkgears, the Play
       emulator) already recreates its own swapchain on the windowed ->
       fullscreen transition, so this naturally engages FLIP4 at exactly the
       right moment with no extra plumbing needed. VK_TEGRA_DC_PRESENT_ALLOW_WINDOWED=1
       overrides this for testing the FLIP4 path itself on a non-fullscreen
       window (e.g. vkcube's default 500x500) -- out_x/out_y will be wrong
       in that case, expected and fine for that specific purpose. */
    bool flip_is_fullscreen = false;
    int flip_detected_dc = detect_dc_for_window(surf->dpy, surf->window, &flip_is_fullscreen);
    if (!flip_is_fullscreen) {
        static int allow_windowed = -1;
        if (allow_windowed < 0) {
            const char *e = getenv("VK_TEGRA_DC_PRESENT_ALLOW_WINDOWED");
            allow_windowed = (e && atoi(e) != 0) ? 1 : 0;
        }
        if (!allow_windowed) {
            LOG_INFO("CreateSwapchainKHR: window is not fullscreen on its target display; "
                     "falling through to native WSI (tearing) -- FLIP4 only engages for "
                     "fullscreen windows, see README.md. Set VK_TEGRA_DC_PRESENT_ALLOW_WINDOWED=1 to override.");
            return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
        }
    }

    /* IMMEDIATE MODE GATE: VK_PRESENT_MODE_IMMEDIATE_KHR means the app
       explicitly does not want vsync and explicitly accepts tearing --
       there is no tearing problem for this layer to fix for that app, and
       our own pipeline (per-frame compute-shader GOB conversion, a
       synchronous tegra_dc_ext_pin_windows() inside every FLIP4 ioctl,
       extra semaphore/fence round-trips for the Acquire/Present bridge)
       has real, unavoidable per-frame CPU/GPU cost on top of whatever the
       app's own rendering takes -- pure overhead for an app that
       explicitly asked to skip vsync for maximum throughput and doesn't
       care about tearing. Found 2026-08-18: `gears -f` (fullscreen,
       without `-vs`, requesting IMMEDIATE) ran at ~417fps under this
       layer versus ~700fps natively -- a large, real throughput
       regression with zero benefit to that app, since it already accepts
       tearing by asking for IMMEDIATE in the first place. Falls through
       to native passthrough WSI, exactly like the fullscreen gate above,
       for the same reason: no benefit to this app from engaging FLIP4,
       real cost from doing so anyway. VK_TEGRA_DC_PRESENT_ALLOW_IMMEDIATE=1
       overrides this for testing FLIP4 against an IMMEDIATE-mode
       swapchain specifically. */
    if (ci->presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
        static int allow_immediate = -1;
        if (allow_immediate < 0) {
            const char *e = getenv("VK_TEGRA_DC_PRESENT_ALLOW_IMMEDIATE");
            allow_immediate = (e && atoi(e) != 0) ? 1 : 0;
        }
        if (!allow_immediate) {
            LOG_INFO("CreateSwapchainKHR: app requested VK_PRESENT_MODE_IMMEDIATE_KHR (no "
                     "vsync, tearing accepted); falling through to native WSI -- FLIP4 has "
                     "no benefit and real per-frame overhead for an app that doesn't want "
                     "vsync anyway, see README.md. Set VK_TEGRA_DC_PRESENT_ALLOW_IMMEDIATE=1 to override.");
            return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
        }
    }

    /* No layer-side opinion about image count at all -- this layer
     * doesn't clamp or renegotiate ci->minImageCount against anything.
     * The app already saw the real driver's own minImageCount/
     * maxImageCount from layer_GetPhysicalDeviceSurfaceCapabilitiesKHR
     * before deciding what to request here, exactly as it would without
     * this layer present; we just honor that decision, the same as a
     * real ICD's CreateSwapchainKHR would. See README.md, "Update
     * 2026-08-21", for the investigation that led here (this layer used
     * to enforce its own MIN_IMAGES/MAX_IMAGES floor and ceiling).
     *
     * VK_TEGRA_DC_PRESENT_MIN_IMAGES remains as an explicit, opt-in
     * override for deliberately testing a different count than the app
     * itself would ever request -- forces want to exactly that value.
     * Not part of "normal" behavior; only applies if you set it. */
    uint32_t want = ci->minImageCount;
    LOG_INFO("CreateSwapchainKHR: app requested minImageCount=%u", ci->minImageCount);
    {
        static long force_count = -2;   /* -2 = not yet read, -1 = confirmed unset */
        if (force_count == -2) {
            const char *e = getenv("VK_TEGRA_DC_PRESENT_MIN_IMAGES");
            force_count = e ? atol(e) : -1;
        }
        if (force_count >= 0) want = (uint32_t)force_count;
    }
    /* The one unavoidable exception: images[] below is a fixed-size
     * array, so this is a hard memory-safety bound, not a policy choice
     * -- see MAX_SWAPCHAIN_IMAGES's own comment near the top of this
     * file. Applies even to an explicit VK_TEGRA_DC_PRESENT_MIN_IMAGES
     * override; there's no way to honor a request past it. */
    if (want > MAX_SWAPCHAIN_IMAGES) {
        LOG_WARN("CreateSwapchainKHR: minImageCount=%u exceeds this layer's hard cap of %d, "
                 "clamping -- see README.md", want, MAX_SWAPCHAIN_IMAGES);
        want = MAX_SWAPCHAIN_IMAGES;
    }

    /* Reject formats we don't support. */
    switch (ci->imageFormat) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_SRGB:
        break;
    default:
        LOG_WARN("CreateSwapchainKHR: unsupported format %d, falling through to passthrough", ci->imageFormat);
        return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
    }

    Swapchain *sc = calloc(1, sizeof(*sc));
    if (!sc) return VK_ERROR_OUT_OF_HOST_MEMORY;
    sc->magic = SWAPCHAIN_MAGIC;
    sc->dev   = dev;
    sc->surf  = surf;
    sc->image_count = want;
    sc->extent  = ci->imageExtent;
    sc->format  = ci->imageFormat;
    sc->color_space = ci->imageColorSpace;
    sc->present_mode = ci->presentMode;
    {
        /* VK_TEGRA_DC_PRESENT_FORCE_FIFO: diagnostic override to force FIFO instead
           of whatever the app requested, to test whether MAILBOX's
           displaced-image semaphore bookkeeping (worker_post/QueuePresentKHR)
           is implicated in a given bug, without touching app behavior. */
        static int force_fifo = -1;
        if (force_fifo < 0) {
            const char *e = getenv("VK_TEGRA_DC_PRESENT_FORCE_FIFO");
            force_fifo = (e && atoi(e) != 0) ? 1 : 0;
        }
        if (force_fifo) sc->present_mode = VK_PRESENT_MODE_FIFO_KHR;
    }
    sc->image_usage  = ci->imageUsage;
    pthread_mutex_init(&sc->lock, NULL);

    int screen = DefaultScreen(surf->dpy);

    /* Query the app's window depth so we can prefer a matching FBConfig.
       If the app's window is 32-bit RGBA (Chromium, GTK CSD apps, etc.),
       we want our child window to also be 32-bit RGBA so the compositor
       can blend its translucent regions properly. If the app's window is
       24-bit, a 24-bit FBConfig is fine. */
    int parent_depth = 0;
    {
        XWindowAttributes pwa = {0};
        if (XGetWindowAttributes(surf->dpy, surf->window, &pwa)) {
            parent_depth = pwa.depth;
        }
    }

    sc->fbcfg = pick_fbconfig(surf->dpy, screen, sc->format, parent_depth, &sc->visinfo);
    if (!sc->fbcfg || !sc->visinfo) {
        LOG_ERR("pick_fbconfig: no suitable FBConfig for format %d", sc->format);
        free(sc);
        return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
    }
    LOG_INFO("FBConfig visual: depth=%d (parent depth=%d)", sc->visinfo->depth, parent_depth);

    /* Create the GLX child window inside the app's surface window. We use
       our own visual (from the FBConfig) so GLX is happy. The app's window
       still has whatever visual the app chose; we never touch it directly. */
    {
        uint32_t pw = 0, ph = 0; window_size(surf, &pw, &ph);
        if (pw == 0 || ph == 0) { pw = sc->extent.width; ph = sc->extent.height; }
        sc->win_w = (int)pw; sc->win_h = (int)ph;

        sc->child_colormap = XCreateColormap(surf->dpy, surf->window,
                                              sc->visinfo->visual, AllocNone);
        XSetWindowAttributes swa = {0};
        swa.colormap = sc->child_colormap;
        swa.background_pixel = 0;
        swa.border_pixel = 0;
        /* No event mask — we don't want to receive events on the child,
           and even if we did, they'd go to whoever owns the X event queue. */
        sc->child_window = XCreateWindow(surf->dpy, surf->window,
                                         0, 0, pw, ph, 0,
                                         sc->visinfo->depth, InputOutput,
                                         sc->visinfo->visual,
                                         CWColormap | CWBackPixel | CWBorderPixel,
                                         &swa);
        if (!sc->child_window) {
            LOG_ERR("XCreateWindow(child) failed");
            if (sc->child_colormap) XFreeColormap(surf->dpy, sc->child_colormap);
            if (sc->visinfo) XFree(sc->visinfo);
            free(sc);
            return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
        }
        XMapWindow(surf->dpy, sc->child_window);
        XFlush(surf->dpy);
    }

    sc->glctx = create_glx_context(surf->dpy, sc->fbcfg);
    if (!sc->glctx) {
        LOG_ERR("create_glx_context failed");
        XDestroyWindow(surf->dpy, sc->child_window);
        XFreeColormap(surf->dpy, sc->child_colormap);
        if (sc->visinfo) XFree(sc->visinfo);
        free(sc);
        return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
    }
    sc->glctx_owned = true;

    if (!glXMakeCurrent(surf->dpy, sc->child_window, sc->glctx)) {
        LOG_ERR("initial glXMakeCurrent failed");
        glXDestroyContext(surf->dpy, sc->glctx);
        XDestroyWindow(surf->dpy, sc->child_window);
        XFreeColormap(surf->dpy, sc->child_colormap);
        if (sc->visinfo) XFree(sc->visinfo);
        free(sc);
        return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
    }

    if (!resolve_gl_funcs(sc)) goto fail_gl_setup;
    setup_hidden_text(sc); /* best-effort -- failure just leaves sc->text_ready
                               false, checked before every draw_hidden_text call */

    /* FLIP_TEST: open the DC device, claim our window, and create the
     * command pool BEFORE the per-image loop, since each image's
     * create_gob_dest() needs the pool for its per-frame command buffer.
     * This prototype exists specifically
     * to test FLIP4 (see README.md) -- if any of this fails, that's a
     * setup bug worth surfacing loudly, not something to silently paper
     * over with a different presentation mechanism. Hard-fail the
     * swapchain (falls through to real native Vulkan WSI, same as any
     * other failure in this function). */
    sc->flip_out_w = sc->extent.width  > 2560 ? 2560 : sc->extent.width;
    sc->flip_out_h = sc->extent.height > 1600 ? 1600 : sc->extent.height;

    /* Which DC device and window index to target. Hardcoded to tegradc.1 /
     * window 1 for this entire prototype's history (confirmed free of
     * Xorg ownership specifically on DC1 -- see README safety notes) --
     * made runtime-detected 2026-08-16 after discovering the hardcoding
     * meant this file could only ever touch DC1, regardless of which
     * monitor the app's window was actually on. Default: auto-detect via
     * XRandR (detect_dc_for_window, already called above for the
     * FULLSCREEN GATE -- reuse flip_detected_dc rather than detecting
     * again) which physical output the window is on, mapped through a
     * small hardware-specific table (this SoC's fixed DSI-0->DC0 /
     * DP-0->DC1 wiring). VK_TEGRA_DC_PRESENT_DC_INDEX, if set, overrides detection
     * entirely (useful for forcing a specific DC while testing). Falls
     * back to 1 (the historical default) if detection fails for any
     * reason. Window ownership has only been verified on DC1 -- do not
     * assume window 1 is free on a different DC without checking first
     * (see README). */
    int flip_dc_num;
    {
        const char *e = getenv("VK_TEGRA_DC_PRESENT_DC_INDEX");
        if (e) {
            flip_dc_num = atoi(e);
            LOG_INFO("DC%d forced via VK_TEGRA_DC_PRESENT_DC_INDEX", flip_dc_num);
        } else {
            flip_dc_num = flip_detected_dc;
            if (flip_dc_num < 0) {
                LOG_WARN("DC auto-detection failed, falling back to DC1");
                flip_dc_num = 1;
            }
        }
    }
    int flip_win_index = DEFAULT_WIN_INDEX;
    {
        const char *e = getenv("VK_TEGRA_DC_PRESENT_WIN_INDEX");
        flip_win_index = e ? atoi(e) : DEFAULT_WIN_INDEX;
    }
    char flip_dc_path[32];
    snprintf(flip_dc_path, sizeof(flip_dc_path), "/dev/tegra_dc_%d", flip_dc_num);
    LOG_INFO("targeting %s window %d", flip_dc_path, flip_win_index);
    sc->flip_win_index = flip_win_index;

    /* O_CLOEXEC matters here: without it, a helper process the app forks
     * (e.g. a screensaver-inhibit script Qt/KDE apps launch on entering
     * fullscreen) inherits this fd across exec(), and the kernel driver
     * won't release the window claim -- via TEGRA_DC_EXT_GET_WINDOW's
     * matching release logic -- while that unrelated child still holds a
     * duplicate reference, even after we close our own copy. Confirmed via
     * lsof 2026-08-17: dolphin-emu's windowed->fullscreen transition spawns
     * xdg-screensaver/xprop, which briefly held our just-closed DC fd open,
     * causing the immediately-following new swapchain's GET_WINDOW to fail
     * EBUSY. */
    sc->flip_dc_fd = open(flip_dc_path, O_RDWR | O_CLOEXEC);
    if (sc->flip_dc_fd < 0) {
        LOG_ERR("open %s failed: %m", flip_dc_path);
        window_unavailable = true;
        goto fail_perimg;
    }
    if (ioctl(sc->flip_dc_fd, TEGRA_DC_EXT_GET_WINDOW, (unsigned long)flip_win_index) < 0) {
        LOG_ERR("GET_WINDOW %d on %s failed: %m", flip_win_index, flip_dc_path);
        window_unavailable = true;
        goto fail_perimg;
    }

    /* VK_TEGRA_DC_PRESENT_BLOCKHEIGHT_LOG2: block_height_log2 used both for the GOB
     * compute shader's push constants and the FLIP4 windowattr -- see the
     * gob_block_height_log2 comment on the Swapchain struct. */
    {
        static long bhl2 = -1;
        if (bhl2 < 0) {
            const char *e = getenv("VK_TEGRA_DC_PRESENT_BLOCKHEIGHT_LOG2");
            bhl2 = e ? atol(e) : 4;
        }
        sc->gob_block_height_log2 = bhl2;
    }

    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = 0; /* matches dev->graphics_queue selection elsewhere */
    if (dev->d.CreateCommandPool(dev->device, &cpci, NULL, &sc->flip_cpool) != VK_SUCCESS) {
        LOG_ERR("CreateCommandPool failed");
        goto fail_perimg;
    }
    setup_hidden_snapshot(dev, sc); /* best-effort, same shape as setup_hidden_text
        above -- needs sc->flip_cpool, so must come after it's created */

    if (!create_gob_pipeline(dev, sc)) {
        LOG_ERR("create_gob_pipeline failed");
        goto fail_perimg;
    }

    /* Allocate per-image Vulkan resources: the app-facing OPTIMAL image and
     * its semaphores (create_app_image/create_exportable_semaphores), plus
     * the GOB block-linear destination buffer (create_gob_dest) FLIP4
     * actually presents. */
    for (uint32_t i = 0; i < sc->image_count; i++) {
        VkResult r = create_app_image(dev, sc, &sc->images[i]);
        if (r != VK_SUCCESS) { LOG_ERR("create_app_image[%u]: %d", i, r); goto fail_perimg; }
        r = create_exportable_semaphores(dev, &sc->images[i]);
        if (r != VK_SUCCESS) { LOG_ERR("create_exportable_semaphores[%u]: %d", i, r); goto fail_perimg; }
        if (!create_gob_dest(dev, sc, &sc->images[i])) {
            LOG_ERR("create_gob_dest[%u] failed", i);
            goto fail_perimg;
        }

        /* Pre-signal gl_sample_done so the first Acquire doesn't block. */
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &sc->images[i].gl_sample_done;
        VkResult psr = queue_submit_locked(dev, dev->graphics_queue, 1, &si, VK_NULL_HANDLE);
        if (psr != VK_SUCCESS) {
            LOG_ERR("pre-signal QueueSubmit for image %u failed: %d", i, psr);
            goto fail_perimg;
        }
    }
    LOG_INFO("ready, window %d, out %ux%u",
             sc->flip_win_index, sc->flip_out_w, sc->flip_out_h);

    /* Release the GLX context from this thread before the worker takes it. */
    glXMakeCurrent(surf->dpy, None, NULL);

    /* Start the worker. From this point on, the worker owns sc->glctx. */
    pthread_mutex_init(&sc->worker_lock, NULL);
    pthread_cond_init(&sc->worker_cv_pending, NULL);
    pthread_cond_init(&sc->worker_cv_done, NULL);
    sc->worker_running = true;
    if (pthread_create(&sc->worker, NULL, worker_thread_main, sc) != 0) {
        LOG_ERR("pthread_create(worker) failed");
        sc->worker_running = false;
        goto fail_perimg;
    }

    track_swapchain(sc);

    surf->sc_decision_valid = true;
    surf->sc_wants_flip4 = true;

    *pOut = (VkSwapchainKHR)(uintptr_t)sc;
    LOG_INFO("CreateSwapchainKHR -> sc=%p %ux%u fmt=%d images=%u present_mode=%d (async worker)",
             sc, sc->extent.width, sc->extent.height, sc->format,
             sc->image_count, sc->present_mode);
    return VK_SUCCESS;

fail_perimg:
    for (uint32_t i = 0; i < sc->image_count; i++) destroy_perimage(dev, sc, &sc->images[i]);
    if (sc->gob_dpool)           dev->d.DestroyDescriptorPool(dev->device, sc->gob_dpool, NULL);
    if (sc->gob_pipeline)        dev->d.DestroyPipeline(dev->device, sc->gob_pipeline, NULL);
    if (sc->gob_pipeline_layout) dev->d.DestroyPipelineLayout(dev->device, sc->gob_pipeline_layout, NULL);
    if (sc->gob_dsl)             dev->d.DestroyDescriptorSetLayout(dev->device, sc->gob_dsl, NULL);
    /* snap_cmdbuf is allocated from flip_cpool, freed implicitly below --
       snap_image/snap_mem/snap_fence are separate objects, not owned by
       any pool, and need their own explicit teardown. */
    if (sc->snap_fence) dev->d.DestroyFence(dev->device, sc->snap_fence, NULL);
    if (sc->snap_image) dev->d.DestroyImage(dev->device, sc->snap_image, NULL);
    if (sc->snap_mem)   dev->d.FreeMemory(dev->device, sc->snap_mem, NULL);
    if (sc->flip_cpool) dev->d.DestroyCommandPool(dev->device, sc->flip_cpool, NULL);
    if (sc->flip_dc_fd >= 0) close(sc->flip_dc_fd);
fail_gl_setup:
    glXMakeCurrent(surf->dpy, None, NULL);
    if (sc->glctx_owned && sc->glctx) glXDestroyContext(surf->dpy, sc->glctx);
    if (sc->child_window) XDestroyWindow(surf->dpy, sc->child_window);
    if (sc->child_colormap) XFreeColormap(surf->dpy, sc->child_colormap);
    if (sc->visinfo) XFree(sc->visinfo);
    free(sc);
    if (window_unavailable) {
        /* Hard fail instead of the usual soft fallback: falling through to
         * native WSI here means the app keeps running and, per every app
         * tested so far, immediately does its own windowed<->fullscreen
         * swapchain recreation dance in response -- which tears down and
         * rebuilds this layer's own (GLX-context-owning) swapchain resources
         * again right away. Confirmed 2026-08-22: a second fullscreen app
         * landing here while a first already owns the only hardware overlay
         * window hangs forever inside NVIDIA's closed glXMakeCurrent on
         * exactly that immediately-following recreate (gdb backtrace pinned
         * it to this function's own glXMakeCurrent call, stuck in
         * libGLX_nvidia.so/libnvidia-glcore.so, while the FIRST app's own
         * swapchain kept flipping normally and completely unaffected the
         * whole time -- so it's this app's own churn wedging itself, not
         * contention from the first app). Returning a real error here
         * instead means the app's normal Vulkan error handling decides what
         * happens next (most apps exit or surface an error rather than
         * silently retry-looping into the same wedge).
         * VK_ERROR_NATIVE_WINDOW_IN_USE_KHR is the spec-correct code for
         * "the native window/surface is already in use by another Vulkan
         * instance" -- precisely this situation. */
        LOG_ERR("CreateSwapchainKHR: FLIP4 hardware overlay window unavailable "
                 "(already owned by another process) -- returning "
                 "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR instead of falling back to "
                 "native WSI, see comment above this line in flip_layer.c");
        return VK_ERROR_NATIVE_WINDOW_IN_USE_KHR;
    }
    /* Soft fail: fall through to the real Vulkan WSI so the app still runs (with tearing). */
    return fallback_to_native_swapchain(dev, device, ci, surf, pAlloc, pOut);
}

VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL
layer_DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                           const VkAllocationCallbacks *pAlloc) {
    if (!swapchain) return;
    LOG_INFO("DestroySwapchainKHR: swapchain=%p", (void *)swapchain);
    if (is_dead_swapchain(swapchain)) {
        /* Double-destroy on a handle we already tombstoned -- also
           undefined behavior per spec (like the stale-Acquire race this
           tombstoning was added for, see is_dead_swapchain's comment),
           but never forward it to the ICD: it was never a real native
           handle in the first place. Log and stop here. */
        LOG_WARN("DestroySwapchainKHR: swapchain=%p already destroyed, ignoring "
                 "double-destroy", (void *)swapchain);
        return;
    }
    Swapchain *sc = as_swapchain(swapchain);
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!sc) { if (dev) dev->d.DestroySwapchainKHR(device, swapchain, pAlloc); return; }

    /* Drain any in-flight work. */
    dev->d.DeviceWaitIdle(dev->device);

    untrack_swapchain(sc);

    /* Shut down the worker before touching GL resources — the worker owns the
       GLX context. After worker_shutdown returns, no thread has the context
       current; we can take it here for the final cleanup. */
    worker_shutdown(sc);

    pthread_mutex_lock(&sc->lock);
    if (sc->glctx) {
        glXMakeCurrent(sc->surf->dpy, sc->child_window, sc->glctx);
        for (uint32_t i = 0; i < sc->image_count; i++) destroy_perimage(dev, sc, &sc->images[i]);
        if (sc->gob_dpool)           dev->d.DestroyDescriptorPool(dev->device, sc->gob_dpool, NULL);
        if (sc->gob_pipeline)        dev->d.DestroyPipeline(dev->device, sc->gob_pipeline, NULL);
        if (sc->gob_pipeline_layout) dev->d.DestroyPipelineLayout(dev->device, sc->gob_pipeline_layout, NULL);
        if (sc->gob_dsl)             dev->d.DestroyDescriptorSetLayout(dev->device, sc->gob_dsl, NULL);
        /* snap_image/snap_mem/snap_fence aren't owned by any pool -- see the
           matching comment in the fail_perimg cleanup path above. */
        if (sc->snap_fence) dev->d.DestroyFence(dev->device, sc->snap_fence, NULL);
        if (sc->snap_image) dev->d.DestroyImage(dev->device, sc->snap_image, NULL);
        if (sc->snap_mem)   dev->d.FreeMemory(dev->device, sc->snap_mem, NULL);
        /* Destroys the per-image flip_cmdbuf allocations implicitly. */
        if (sc->flip_cpool) dev->d.DestroyCommandPool(dev->device, sc->flip_cpool, NULL);
        glXMakeCurrent(sc->surf->dpy, None, NULL);
        if (sc->glctx_owned) glXDestroyContext(sc->surf->dpy, sc->glctx);
    }
    if (sc->child_window)   XDestroyWindow(sc->surf->dpy, sc->child_window);
    if (sc->child_colormap) XFreeColormap (sc->surf->dpy, sc->child_colormap);
    if (sc->visinfo) XFree(sc->visinfo);
    pthread_mutex_unlock(&sc->lock);
    pthread_mutex_destroy(&sc->lock);
    pthread_cond_destroy(&sc->worker_cv_pending);
    pthread_cond_destroy(&sc->worker_cv_done);
    pthread_mutex_destroy(&sc->worker_lock);
    /* Zero everything (defensive -- nothing should read any other field
       from a dead handle, but stale pointers are one less thing to worry
       about if something ever does), then tombstone rather than free().
       Deliberately never freed: as_swapchain()/is_dead_swapchain() rely on
       this exact address still being readable and still holding a magic
       value for the entire remaining lifetime of the process, so that any
       later call on this handle -- however it got here, whatever bug in
       the app produced it -- is recognized as "used to be ours" and
       rejected with a proper Vulkan error instead of being forwarded to
       the real ICD as a foreign, unallocated handle it crashes on. See
       is_dead_swapchain's comment (2026-08-18, Flatpak DDNet crash) for
       the full story. Costs one small, permanent allocation per swapchain
       ever created by an app using this layer -- swapchains are created
       rarely enough (window resizes, fullscreen toggles) that this is a
       reasonable trade for turning a hard crash into a graceful error. */
    memset(sc, 0, sizeof(*sc));
    sc->magic = SWAPCHAIN_MAGIC_DEAD;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_GetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                             uint32_t *pCount, VkImage *pImages) {
    /* See is_dead_swapchain's comment: never forward a handle that used to
       be ours to the real ICD, it's never a valid native handle. */
    if (is_dead_swapchain(swapchain)) return VK_ERROR_OUT_OF_DATE_KHR;
    Swapchain *sc = as_swapchain(swapchain);
    if (!sc) {
        DevNode *dev = dev_lookup(dispatch_key(device));
        return dev->d.GetSwapchainImagesKHR(device, swapchain, pCount, pImages);
    }
    if (!pImages) { *pCount = sc->image_count; return VK_SUCCESS; }
    uint32_t n = *pCount < sc->image_count ? *pCount : sc->image_count;
    for (uint32_t i = 0; i < n; i++) pImages[i] = sc->images[i].image;
    *pCount = n;
    return n == sc->image_count ? VK_SUCCESS : VK_INCOMPLETE;
}

/* ----------------------------------------------------------------------- */
/* Acquire / Present                                                       */
/* ----------------------------------------------------------------------- */

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_AcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain,
                           uint64_t timeout, VkSemaphore semaphore, VkFence fence,
                           uint32_t *pIndex) {
    /* See is_dead_swapchain's comment: this is the crash this whole
       tombstoning scheme exists to prevent -- an app calling Acquire on a
       swapchain it (or another of its own threads) already destroyed must
       get a real Vulkan error here, never a blind forward of a handle
       that was never a valid native one to begin with.
       VK_ERROR_OUT_OF_DATE_KHR is the spec-correct "this swapchain is no
       longer usable, recreate it" signal -- apps generally already handle
       it, which may even let this self-recover instead of crashing. */
    if (is_dead_swapchain(swapchain)) return VK_ERROR_OUT_OF_DATE_KHR;
    Swapchain *sc = as_swapchain(swapchain);
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!sc) return dev->d.AcquireNextImageKHR(device, swapchain, timeout, semaphore, fence, pIndex);

    pthread_mutex_lock(&sc->lock);
    /* Find the next free image. Round-robin among acquired==false images
       that also aren't the worker's current pending slot (worker_pending_idx).

       The pending-slot check matters only under MAILBOX: QueuePresentKHR
       clears acquired=false immediately (before the worker has actually
       consumed the image), so without it a fast MAILBOX app can re-acquire
       and re-present the SAME image while its earlier post is still
       sitting unconsumed in worker_pending_idx. worker_post's mailbox path
       then "displaces" that same idx against itself: the image's
       vk_render_done binary semaphore gets signaled a second time (by the
       new post's own bridge submit) before the first signal is ever
       waited on, which is undefined behaviour and was observed to hang the
       GPU (nvgpu channel-timeout watchdog, not a crash) on real hardware --
       2026-08-17, Play emulator, deterministic after ~8 frames. Confirmed
       MAILBOX-specific: forcing FIFO (which blocks in worker_post until the
       slot is actually drained, so this window can't open) made the hang
       disappear entirely. Under FIFO this check is always false since a
       slot is never both free and still pending. */
    uint32_t idx = sc->next_acquire;
    uint32_t tried = 0;
    bool busy = true;
    while (tried < sc->image_count) {
        busy = sc->images[idx].acquired;
        if (!busy) {
            pthread_mutex_lock(&sc->worker_lock);
            if (sc->worker_pending && sc->worker_pending_idx == idx) busy = true;
            pthread_mutex_unlock(&sc->worker_lock);
        }
        if (!busy) break;
        idx = (idx + 1) % sc->image_count;
        tried++;
    }
    if (busy) {
        pthread_mutex_unlock(&sc->lock);
        return VK_NOT_READY;
    }
    sc->images[idx].acquired = true;
    sc->next_acquire = (idx + 1) % sc->image_count;
    TRACE_SYNC("acquire chosen idx=%u tried=%u", idx, tried);

    /* Reset our internal acquire_fence (it was either signaled-at-creation
       for the first N acquires, or signaled by the previous bridge submit). */
    dev->d.ResetFences(dev->device, 1, &sc->images[idx].acquire_fence);

    /* Bridge submit: wait on the per-image gl_sample_done semaphore, signal
       the app's requested acquire semaphore and/or fence, AND signal our
       internal acquire_fence. The fence lets us CPU-block here until the
       worker has actually finished sampling the image, which is the real
       backpressure point: without this, the app's loop runs unbounded
       (matching the worker's vsync rate) and burns CPU. */
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.waitSemaphoreCount   = 1;
    si.pWaitSemaphores      = &sc->images[idx].gl_sample_done;
    si.pWaitDstStageMask    = &stage;
    if (semaphore) { si.signalSemaphoreCount = 1; si.pSignalSemaphores = &semaphore; }
    TRACE_SYNC("acquire idx=%u bridge submit: wait gl_sample_done", idx);
    VkResult r = queue_submit_locked(dev, dev->graphics_queue, 1, &si, sc->images[idx].acquire_fence);
    pthread_mutex_unlock(&sc->lock);
    if (r != VK_SUCCESS) {
        LOG_ERR("AcquireNextImageKHR: bridge QueueSubmit failed: %d", r);
        return r;
    }

    /* CPU-block until our internal fence signals. This is the backpressure
       point that paces the app's render loop to actual presentation rate. */
    TRACE_SYNC("acquire idx=%u WaitForFences(acquire_fence) begin", idx);
    r = dev->d.WaitForFences(dev->device, 1, &sc->images[idx].acquire_fence, VK_TRUE, timeout);
    TRACE_SYNC("acquire idx=%u WaitForFences(acquire_fence) end ret=%d", idx, r);
    if (r == VK_TIMEOUT) return VK_TIMEOUT;
    if (r != VK_SUCCESS) {
        LOG_ERR("AcquireNextImageKHR: WaitForFences failed: %d", r);
        return r;
    }

    /* If the app passed its OWN fence (separate from our internal one), we
       need to also signal it. Easiest: do a second tiny submit that signals
       just the app's fence. Skip if no app fence. */
    if (fence) {
        VkSubmitInfo si2 = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        r = queue_submit_locked(dev, dev->graphics_queue, 1, &si2, fence);
        if (r != VK_SUCCESS) {
            LOG_ERR("AcquireNextImageKHR: app-fence signal submit failed: %d", r);
        }
    }

    *pIndex = idx;
    return VK_SUCCESS;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueWaitIdle(VkQueue queue) {
    DevNode *dev = dev_lookup(dispatch_key(queue));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;
    /* vkQueueWaitIdle's queue parameter is externally synchronized too (same
       spec requirement as vkQueueSubmit -- see the submit_lock comment on
       DevNode). Without this lock, this call can run concurrently with our
       worker thread's queue_submit_locked() bridge submits on the same
       queue from the app's own thread, hitting the same Tegra driver race
       that queue_submit_locked was built to prevent (observed as
       DEVICE_LOST, 2026-08-17, Play emulator: its render thread calls
       vkQueueWaitIdle while our worker submits the GOB compute pass). */
    pthread_mutex_lock(&dev->submit_lock);
    VkResult r = dev->d.QueueWaitIdle(queue);
    pthread_mutex_unlock(&dev->submit_lock);
    if (r != VK_SUCCESS) {
        LOG_ERR("vkQueueWaitIdle FAILED: ret=%d queue=%p", r, (void*)queue);
    }
    return r;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_DeviceWaitIdle(VkDevice device) {
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dev->d.DeviceWaitIdle(device);
    if (r != VK_SUCCESS) {
        LOG_ERR("vkDeviceWaitIdle FAILED: ret=%d", r);
    }
    return r;
}

/* Track swapchains in a global list so we can answer "is this image ours" without
   knowing which swapchain it belongs to up front. */
#define MAX_TRACKED_SWAPCHAINS 16
static Swapchain *g_swapchains[MAX_TRACKED_SWAPCHAINS];
static pthread_mutex_t g_sc_lock = PTHREAD_MUTEX_INITIALIZER;

static void track_swapchain(Swapchain *sc) {
    pthread_mutex_lock(&g_sc_lock);
    for (int i = 0; i < MAX_TRACKED_SWAPCHAINS; i++) {
        if (!g_swapchains[i]) { g_swapchains[i] = sc; break; }
    }
    pthread_mutex_unlock(&g_sc_lock);
}
static void untrack_swapchain(Swapchain *sc) {
    pthread_mutex_lock(&g_sc_lock);
    for (int i = 0; i < MAX_TRACKED_SWAPCHAINS; i++) {
        if (g_swapchains[i] == sc) { g_swapchains[i] = NULL; break; }
    }
    pthread_mutex_unlock(&g_sc_lock);
}
/* Quick "is this image managed" check. Most barriers will hit non-managed
   images, so we want this to be as cheap as possible. The slowest part is
   acquiring the lock — but since the swapchain set rarely changes, we
   keep a generation counter and a thread-local cache to skip the lock
   entirely when nothing has changed. For simplicity, in the first pass we
   just take the lock and walk; if profiling shows this is still hot, the
   lock-free version is straightforward. */
static bool image_is_managed(VkImage img) {
    if (!img) return false;
    pthread_mutex_lock(&g_sc_lock);
    bool found = false;
    for (int i = 0; i < MAX_TRACKED_SWAPCHAINS && !found; i++) {
        Swapchain *sc = g_swapchains[i];
        if (!sc) continue;
        for (uint32_t j = 0; j < sc->image_count; j++) {
            if (sc->images[j].image == img) { found = true; break; }
        }
    }
    pthread_mutex_unlock(&g_sc_lock);
    return found;
}

/* Fast-path: are we tracking ANY swapchains at all? If not, no barriers can
   possibly hit our images, so skip the per-barrier check entirely. */
static bool any_swapchains_tracked(void) {
    pthread_mutex_lock(&g_sc_lock);
    bool any = false;
    for (int i = 0; i < MAX_TRACKED_SWAPCHAINS; i++) {
        if (g_swapchains[i]) { any = true; break; }
    }
    pthread_mutex_unlock(&g_sc_lock);
    return any;
}

/* Rewrite VK_IMAGE_LAYOUT_PRESENT_SRC_KHR (and SHARED_PRESENT_KHR) on barriers
   targeting our managed images. The driver can't transition a non-swapchain
   image to PRESENT_SRC — it tries to invoke present-engine metadata that doesn't
   exist for our externally-allocated images, and faults the GPU. We rewrite
   to SHADER_READ_ONLY_OPTIMAL, which is what we actually want anyway since GL
   will sample the image after the app is done with it. */
static VkImageLayout fix_layout(VkImageLayout l) {
    if (l == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (l == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR) return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return l;
}

VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL
layer_CmdPipelineBarrier(VkCommandBuffer cb,
                          VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                          VkDependencyFlags depFlags,
                          uint32_t memBarrierCount, const VkMemoryBarrier *memBarriers,
                          uint32_t bufBarrierCount, const VkBufferMemoryBarrier *bufBarriers,
                          uint32_t imgBarrierCount, const VkImageMemoryBarrier *imgBarriers) {
    DevNode *dev = dev_lookup(dispatch_key(cb));
    if (!dev || !dev->d.CmdPipelineBarrier) return;

    /* Fast path: no image barriers, or no swapchains tracked. Pass through with
       no allocation, no lock, no copy. This is the path 99% of barriers take
       in a real application — the swapchain-image barriers are the rare case. */
    if (imgBarrierCount == 0 || !any_swapchains_tracked()) {
        dev->d.CmdPipelineBarrier(cb, srcStage, dstStage, depFlags,
                                   memBarrierCount, memBarriers,
                                   bufBarrierCount, bufBarriers,
                                   imgBarrierCount, imgBarriers);
        return;
    }

    /* Slow path: walk the image barriers checking for managed images. Only
       allocate a copy if at least one barrier actually needs rewriting. */
    bool any_managed = false;
    for (uint32_t i = 0; i < imgBarrierCount; i++) {
        if (image_is_managed(imgBarriers[i].image)) { any_managed = true; break; }
    }
    if (!any_managed) {
        dev->d.CmdPipelineBarrier(cb, srcStage, dstStage, depFlags,
                                   memBarrierCount, memBarriers,
                                   bufBarrierCount, bufBarriers,
                                   imgBarrierCount, imgBarriers);
        return;
    }

    VkImageMemoryBarrier *fixed = malloc(imgBarrierCount * sizeof(*fixed));
    if (!fixed) {
        /* Best effort: pass through unmodified. May fault but at least
           doesn't drop the barrier. */
        dev->d.CmdPipelineBarrier(cb, srcStage, dstStage, depFlags,
                                   memBarrierCount, memBarriers,
                                   bufBarrierCount, bufBarriers,
                                   imgBarrierCount, imgBarriers);
        return;
    }
    memcpy(fixed, imgBarriers, imgBarrierCount * sizeof(*fixed));
    for (uint32_t i = 0; i < imgBarrierCount; i++) {
        if (image_is_managed(fixed[i].image)) {
            fixed[i].oldLayout = fix_layout(fixed[i].oldLayout);
            fixed[i].newLayout = fix_layout(fixed[i].newLayout);
        }
    }
    dev->d.CmdPipelineBarrier(cb, srcStage, dstStage, depFlags,
                               memBarrierCount, memBarriers,
                               bufBarrierCount, bufBarriers,
                               imgBarrierCount, fixed);
    free(fixed);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_EndCommandBuffer(VkCommandBuffer cb) {
    DevNode *dev = dev_lookup(dispatch_key(cb));
    if (!dev || !dev->d.EndCommandBuffer) return VK_ERROR_INITIALIZATION_FAILED;
    return dev->d.EndCommandBuffer(cb);
}

/* vkCreateRenderPass intercept.

   When a render pass's attachment description has finalLayout (or
   initialLayout) set to PRESENT_SRC_KHR, the driver will perform an implicit
   layout transition at the end of the render pass execution. For our
   managed (non-WSI) swapchain images that's the same fault as a manual
   PRESENT_SRC barrier — the driver tries to invoke present-engine metadata
   that doesn't exist for externally-allocated images, and faults the GPU.

   Unlike with vkCmdPipelineBarrier, at vkCreateRenderPass time we don't
   know which images the render pass will be used with — that's determined
   later by the framebuffer. We pessimistically rewrite ANY PRESENT_SRC
   attachment layout to SHADER_READ_ONLY_OPTIMAL. This is safe because:
   - When our layer is active, we replace the swapchain entirely. There are
     no "real" presentable images in the application; all swapchain images
     are our managed ones, and they all want SHADER_READ_ONLY_OPTIMAL at
     present time anyway.
   - For non-swapchain attachments, applications shouldn't be specifying
     PRESENT_SRC anyway — that layout only exists for swapchain images.
     If an app does it incorrectly, our rewrite improves correctness. */
VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateRenderPass(VkDevice device,
                        const VkRenderPassCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkRenderPass *pRenderPass) {
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!dev || !dev->d.CreateRenderPass) return VK_ERROR_INITIALIZATION_FAILED;
    if (!pCreateInfo || pCreateInfo->attachmentCount == 0)
        return dev->d.CreateRenderPass(device, pCreateInfo, pAllocator, pRenderPass);

    /* Scan for PRESENT_SRC attachments. */
    bool any = false;
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
        VkImageLayout il = pCreateInfo->pAttachments[i].initialLayout;
        VkImageLayout fl = pCreateInfo->pAttachments[i].finalLayout;
        if (il == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || il == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR ||
            fl == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || fl == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR) {
            any = true; break;
        }
    }
    if (!any) return dev->d.CreateRenderPass(device, pCreateInfo, pAllocator, pRenderPass);

    VkAttachmentDescription *fixed = malloc(pCreateInfo->attachmentCount * sizeof(*fixed));
    if (!fixed) return dev->d.CreateRenderPass(device, pCreateInfo, pAllocator, pRenderPass);
    memcpy(fixed, pCreateInfo->pAttachments,
           pCreateInfo->attachmentCount * sizeof(*fixed));
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
        fixed[i].initialLayout = fix_layout(fixed[i].initialLayout);
        fixed[i].finalLayout   = fix_layout(fixed[i].finalLayout);
    }
    VkRenderPassCreateInfo mod = *pCreateInfo;
    mod.pAttachments = fixed;
    VkResult r = dev->d.CreateRenderPass(device, &mod, pAllocator, pRenderPass);
    free(fixed);
    return r;
}

/* vkCreateRenderPass2 / vkCreateRenderPass2KHR intercept.
   Same PRESENT_SRC_KHR rewrite as v1, applied to the v2 struct.
   Vulkan 1.2 apps use this entrypoint instead of v1. */
VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateRenderPass2(VkDevice device,
                         const VkRenderPassCreateInfo2 *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkRenderPass *pRenderPass) {
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!dev || !dev->d.CreateRenderPass2) return VK_ERROR_INITIALIZATION_FAILED;
    if (!pCreateInfo || pCreateInfo->attachmentCount == 0)
        return dev->d.CreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass);

    bool any = false;
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
        VkImageLayout il = pCreateInfo->pAttachments[i].initialLayout;
        VkImageLayout fl = pCreateInfo->pAttachments[i].finalLayout;
        if (il == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || il == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR ||
            fl == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || fl == VK_IMAGE_LAYOUT_SHARED_PRESENT_KHR) {
            any = true; break;
        }
    }
    if (!any) return dev->d.CreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass);

    VkAttachmentDescription2 *fixed = malloc(pCreateInfo->attachmentCount * sizeof(*fixed));
    if (!fixed) return dev->d.CreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass);
    memcpy(fixed, pCreateInfo->pAttachments,
           pCreateInfo->attachmentCount * sizeof(*fixed));
    for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
        fixed[i].initialLayout = fix_layout(fixed[i].initialLayout);
        fixed[i].finalLayout   = fix_layout(fixed[i].finalLayout);
    }
    VkRenderPassCreateInfo2 mod = *pCreateInfo;
    mod.pAttachments = fixed;
    VkResult r = dev->d.CreateRenderPass2(device, &mod, pAllocator, pRenderPass);
    free(fixed);
    return r;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateRenderPass2KHR(VkDevice device,
                             const VkRenderPassCreateInfo2 *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkRenderPass *pRenderPass) {
    /* KHR alias — same struct, same rewrite logic.  Both d.CreateRenderPass2
       and d.CreateRenderPass2KHR are set to whichever entrypoints the driver
       exposes (with fallback to each other), so layer_CreateRenderPass2 calls
       through correctly regardless of which name the driver uses. */
    return layer_CreateRenderPass2(device, pCreateInfo, pAllocator, pRenderPass);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence) {
    DevNode *dev = dev_lookup(dispatch_key(queue));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;

    static uint64_t submit_seq = 0;
    uint64_t my_seq = 0;
    if (g_diag_wait_after_submit) {
        my_seq = __atomic_add_fetch(&submit_seq, 1, __ATOMIC_SEQ_CST);
        LOG_INFO("DIAG QueueSubmit#%" PRIu64 ": queue=%p cnt=%u fence=%p [waits=%u cbs=%u sigs=%u]",
                 my_seq, (void*)queue, submitCount, (void*)fence,
                 pSubmits[0].waitSemaphoreCount,
                 pSubmits[0].commandBufferCount,
                 pSubmits[0].signalSemaphoreCount);
    }

    VkResult r = queue_submit_locked(dev, queue, submitCount, pSubmits, fence);
    if (r != VK_SUCCESS) {
        LOG_ERR("vkQueueSubmit FAILED at seq#%" PRIu64 ": ret=%d queue=%p submitCount=%u fence=%p",
                my_seq, r, (void*)queue, submitCount, (void*)fence);
        for (uint32_t i = 0; i < submitCount; i++) {
            LOG_ERR("  pSubmits[%u]: waitSem=%u cmdBuf=%u sigSem=%u",
                    i, pSubmits[i].waitSemaphoreCount,
                    pSubmits[i].commandBufferCount, pSubmits[i].signalSemaphoreCount);
        }
        return r;
    }

    if (g_diag_wait_after_submit) {
        VkResult wr = dev->d.DeviceWaitIdle(dev->device);
        if (wr != VK_SUCCESS) {
            LOG_ERR("DIAG DeviceWaitIdle AFTER QueueSubmit#%" PRIu64 " returned %d "
                    "(submit faulted: queue=%p cnt=%u cb_in_submit=%u)",
                    my_seq, wr, (void*)queue, submitCount,
                    submitCount > 0 ? pSubmits[0].commandBufferCount : 0);
        }
    }

    return r;
}

/* Same lock as layer_QueueSubmit. Without this, an app that submits with
   vkQueueSubmit2 (libplacebo, so mpv) and our worker reach the queue at the
   same time, and the app can wait forever for a submit that got lost. */
static VkResult queue_submit2_locked(VkQueue queue, bool khr, uint32_t submitCount,
                                     const VkSubmitInfo2KHR *pSubmits, VkFence fence) {
    DevNode *dev = dev_lookup(dispatch_key(queue));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&dev->submit_lock);
    VkResult r = (khr ? dev->d.QueueSubmit2KHR : dev->d.QueueSubmit2)(queue, submitCount, pSubmits, fence);
    pthread_mutex_unlock(&dev->submit_lock);
    if (r != VK_SUCCESS)
        LOG_ERR("vkQueueSubmit2 FAILED: ret=%d queue=%p submitCount=%u", r, (void*)queue, submitCount);
    if (g_diag_wait_after_submit) {
        VkResult wr = dev->d.DeviceWaitIdle(dev->device);
        if (wr != VK_SUCCESS) LOG_ERR("DIAG DeviceWaitIdle after vkQueueSubmit2 returned %d", wr);
    }
    return r;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueSubmit2(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2KHR *pSubmits, VkFence fence) {
    return queue_submit2_locked(queue, false, submitCount, pSubmits, fence);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueSubmit2KHR(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2KHR *pSubmits, VkFence fence) {
    return queue_submit2_locked(queue, true, submitCount, pSubmits, fence);
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_WaitForFences(VkDevice device, uint32_t fenceCount, const VkFence *pFences,
                     VkBool32 waitAll, uint64_t timeout) {
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dev->d.WaitForFences(device, fenceCount, pFences, waitAll, timeout);
    if (r != VK_SUCCESS) {
        LOG_ERR("vkWaitForFences FAILED: ret=%d fenceCount=%u timeout=%" PRIu64,
                r, fenceCount, timeout);
    }
    return r;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_ResetFences(VkDevice device, uint32_t fenceCount, const VkFence *pFences) {
    DevNode *dev = dev_lookup(dispatch_key(device));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dev->d.ResetFences(device, fenceCount, pFences);
    if (r != VK_SUCCESS) LOG_ERR("vkResetFences FAILED: ret=%d", r);
    return r;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pInfo) {
    /* Queue's dispatch key is the parent device's. */
    DevNode *dev = dev_lookup(dispatch_key(queue));
    if (!dev) return VK_ERROR_INITIALIZATION_FAILED;
    if (g_layer_disabled) {
        pthread_mutex_lock(&dev->submit_lock);
        VkResult r = dev->d.QueuePresentKHR(queue, pInfo);
        pthread_mutex_unlock(&dev->submit_lock);
        return r;
    }

    LOG_DBG("Present entry: queue=%p (graphics_queue=%p) swapchains=%u waitSems=%u",
             (void*)queue, (void*)dev->graphics_queue,
             pInfo->swapchainCount, pInfo->waitSemaphoreCount);

    VkResult overall = VK_SUCCESS;

    for (uint32_t s = 0; s < pInfo->swapchainCount; s++) {
        /* See is_dead_swapchain's comment: never forward a handle that
           used to be ours to the real ICD. */
        if (is_dead_swapchain(pInfo->pSwapchains[s])) {
            VkResult r = VK_ERROR_OUT_OF_DATE_KHR;
            if (pInfo->pResults) pInfo->pResults[s] = r;
            if (overall == VK_SUCCESS) overall = r;
            continue;
        }
        Swapchain *sc = as_swapchain(pInfo->pSwapchains[s]);
        if (!sc) {
            /* Mixed batch — submit just this one through real WSI. */
            VkPresentInfoKHR sub = *pInfo;
            sub.swapchainCount = 1;
            sub.pSwapchains    = &pInfo->pSwapchains[s];
            sub.pImageIndices  = &pInfo->pImageIndices[s];
            sub.pResults       = pInfo->pResults ? &pInfo->pResults[s] : NULL;
            sub.waitSemaphoreCount = (s == 0) ? pInfo->waitSemaphoreCount : 0;
            sub.pWaitSemaphores    = (s == 0) ? pInfo->pWaitSemaphores    : NULL;
            pthread_mutex_lock(&dev->submit_lock);
            VkResult r = dev->d.QueuePresentKHR(queue, &sub);
            pthread_mutex_unlock(&dev->submit_lock);
            if (pInfo->pResults) pInfo->pResults[s] = r;
            if (r != VK_SUCCESS && overall == VK_SUCCESS) overall = r;
            continue;
        }
        uint32_t idx = pInfo->pImageIndices[s];
        if (idx >= sc->image_count) {
            VkResult r = VK_ERROR_OUT_OF_DATE_KHR;
            if (pInfo->pResults) pInfo->pResults[s] = r;
            if (overall == VK_SUCCESS) overall = r;
            continue;
        }

        pthread_mutex_lock(&sc->lock);

        /* Bridge: wait on the app's render-done semaphore(s), signal our
           per-image vk_render_done. Only do this for the first swapchain in
           the batch; subsequent ones don't get the app's waitSemaphores
           applied per WSI semantics. */
        VkPipelineStageFlags stages[16];
        for (int i = 0; i < 16; i++) stages[i] = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        VkSubmitInfo bridge = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        if (s == 0 && pInfo->waitSemaphoreCount > 0) {
            bridge.waitSemaphoreCount = pInfo->waitSemaphoreCount;
            bridge.pWaitSemaphores    = pInfo->pWaitSemaphores;
            bridge.pWaitDstStageMask  = stages;
        }
        bridge.signalSemaphoreCount = 1;
        bridge.pSignalSemaphores = &sc->images[idx].vk_render_done;
        TRACE_SYNC("present idx=%u bridge submit: signal vk_render_done (appWaits=%u)",
                   idx, bridge.waitSemaphoreCount);
        VkResult rb = queue_submit_locked(dev, queue, 1, &bridge, VK_NULL_HANDLE);
        if (rb != VK_SUCCESS) {
            pthread_mutex_unlock(&sc->lock);
            LOG_ERR("QueuePresentKHR: bridge QueueSubmit failed: %d (queue=%p idx=%u waitSems=%u signal=%p)",
                    rb, (void*)queue, idx, pInfo->waitSemaphoreCount,
                    (void*)sc->images[idx].vk_render_done);
            if (pInfo->pResults) pInfo->pResults[s] = rb;
            if (overall == VK_SUCCESS) overall = rb;
            continue;
        }

        /* The actual present work (content conversion + FLIP4) runs on the
           worker thread, which also owns the GLX context used purely for
           vsync pacing (see the FLIP_TEST banner comment near the top of
           this file). In FIFO mode this call blocks if the worker is still
           busy with
           the previous image — that's the natural backpressure point.
           In MAILBOX mode this call returns immediately and reports back
           the index of any image whose place we just took, so we can
           clean up its dangling semaphores before the next iteration.

           sc->lock stays held through worker_post AND the displaced-image
           drop-cleanup submit below (not released right after
           acquired=false, as before) so a concurrent AcquireNextImageKHR
           can never observe a displaced image in the gap between
           worker_post() returning it and its drop-cleanup submit actually
           signalling gl_sample_done -- that gap let a fast MAILBOX app
           (multi-threaded acquire/present) re-acquire and re-present the
           displaced image before its earlier vk_render_done signal had a
           matching wait queued yet, double-signalling that binary
           semaphore and hanging the GPU (nvgpu channel-timeout watchdog).
           Found 2026-08-17, Play emulator: fixing only AcquireNextImageKHR's
           own-pending-slot race (see its round-robin comment) pushed the
           hang from frame ~8 to ~12 instead of eliminating it -- this was
           the second half of the same race. */
        sc->images[idx].acquired = false;

        uint32_t displaced_idx = UINT32_MAX;
        worker_post(sc, idx, &displaced_idx);

        /* MAILBOX drop bookkeeping. If worker_post returned a displaced
           index, that image was Presented earlier but its turn at the
           GLX swap never came. Two things need to happen for its state
           to be consistent for future use:

             1. Consume its vk_render_done semaphore. We had already
                signalled it via the bridge submit for that earlier
                Present. The worker would normally consume it via
                glWaitSemaphoreEXT during its loop iteration; since
                that iteration is skipped we have to consume here, or
                a future Present's bridge submit attempting to signal
                the same binary semaphore is undefined behaviour.

             2. Signal its gl_sample_done semaphore. The next time the
                app calls Acquire on this image, the acquire bridge
                waits on gl_sample_done. Without us signalling it the
                app would deadlock waiting for a frame that never
                actually rendered.

           One bridge submit handles both. The wait/signal happen on
           the queue serially with no actual GPU work between them; the
           submit returns fast. */
        if (displaced_idx != UINT32_MAX) {
            VkPipelineStageFlags drop_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
            VkSubmitInfo drop_si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
            drop_si.waitSemaphoreCount   = 1;
            drop_si.pWaitSemaphores      = &sc->images[displaced_idx].vk_render_done;
            drop_si.pWaitDstStageMask    = &drop_stage;
            drop_si.signalSemaphoreCount = 1;
            drop_si.pSignalSemaphores    = &sc->images[displaced_idx].gl_sample_done;
            TRACE_SYNC("present idx=%u drop-cleanup for displaced_idx=%u: wait vk_render_done, signal gl_sample_done",
                       idx, displaced_idx);
            VkResult rd = queue_submit_locked(dev, queue, 1, &drop_si, VK_NULL_HANDLE);
            if (rd != VK_SUCCESS) {
                LOG_ERR("QueuePresentKHR: mailbox drop cleanup submit failed: %d "
                        "(displaced_idx=%u)", rd, displaced_idx);
                /* Don't propagate to the app — the present that displaced
                   this one is still in flight and is what the app actually
                   wanted. Best effort. */
            }
        }
        pthread_mutex_unlock(&sc->lock);

        if (pInfo->pResults) pInfo->pResults[s] = VK_SUCCESS;
    }
    return overall;
}

/* ----------------------------------------------------------------------- */
/* Device / instance lifecycle                                             */
/* ----------------------------------------------------------------------- */

/* Forward decls. */
static PFN_vkVoidFunction layer_intercept_instance(const char *name);
static PFN_vkVoidFunction layer_intercept_device  (const char *name);
VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetDeviceProcAddr(VkDevice dev, const char *name);
VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetInstanceProcAddr(VkInstance inst, const char *name);

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateInstance(const VkInstanceCreateInfo *ci,
                      const VkAllocationCallbacks *pAlloc,
                      VkInstance *pInst) {
    VkLayerInstanceCreateInfo *lci = (VkLayerInstanceCreateInfo *)ci->pNext;
    while (lci && !(lci->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                    lci->function == VK_LAYER_LINK_INFO))
        lci = (VkLayerInstanceCreateInfo *)lci->pNext;
    if (!lci) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = lci->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    lci->u.pLayerInfo = lci->u.pLayerInfo->pNext;

    /* Like with CreateDevice, the app may not request the instance-level
       external memory capability / physical-device-properties2 extensions.
       They're core in Vulkan 1.1 but still need to be listed if the app
       requested 1.0. Add them if the app didn't, harmlessly redundant if
       it did. */
    static const char *required_inst[] = {
        "VK_KHR_external_memory_capabilities",
        "VK_KHR_get_physical_device_properties2",
    };
    static const uint32_t n_required_inst = 2;
    uint32_t to_add = 0;
    bool need[2] = { true, true };
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
        for (uint32_t j = 0; j < n_required_inst; j++) {
            if (need[j] && !strcmp(ci->ppEnabledExtensionNames[i], required_inst[j])) need[j] = false;
        }
    }
    for (uint32_t j = 0; j < n_required_inst; j++) if (need[j]) to_add++;

    VkInstanceCreateInfo modci = *ci;
    const char **new_exts = NULL;
    if (to_add > 0) {
        uint32_t total = ci->enabledExtensionCount + to_add;
        new_exts = malloc(total * sizeof(const char *));
        if (!new_exts) return VK_ERROR_OUT_OF_HOST_MEMORY;
        memcpy(new_exts, ci->ppEnabledExtensionNames,
               ci->enabledExtensionCount * sizeof(const char *));
        uint32_t k = ci->enabledExtensionCount;
        for (uint32_t j = 0; j < n_required_inst; j++) if (need[j]) new_exts[k++] = required_inst[j];
        modci.enabledExtensionCount = total;
        modci.ppEnabledExtensionNames = new_exts;
    }

    PFN_vkCreateInstance next_create = (PFN_vkCreateInstance)next_gipa(NULL, "vkCreateInstance");
    VkResult r = next_create(&modci, pAlloc, pInst);
    if (new_exts) free(new_exts);
    if (r != VK_SUCCESS) return r;

    InstNode *node = calloc(1, sizeof(*node));
    if (!node) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    node->instance = *pInst;
    node->key = dispatch_key(*pInst);
#define I(name) node->d.name = (PFN_vk##name)next_gipa(*pInst, "vk" #name)
    I(GetInstanceProcAddr);
    I(DestroyInstance);
    I(EnumeratePhysicalDevices);
    I(GetPhysicalDeviceProperties);
    I(GetPhysicalDeviceMemoryProperties);
    I(GetPhysicalDeviceQueueFamilyProperties);
    I(CreateXlibSurfaceKHR);
    I(CreateXcbSurfaceKHR);
    I(DestroySurfaceKHR);
    I(GetPhysicalDeviceSurfaceSupportKHR);
    I(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    I(GetPhysicalDeviceSurfaceFormatsKHR);
    I(GetPhysicalDeviceSurfacePresentModesKHR);
    I(GetPhysicalDeviceSurfaceCapabilities2KHR);
    I(GetPhysicalDeviceSurfaceFormats2KHR);
    I(GetPhysicalDeviceSurfaceCapabilities2EXT);
    I(GetPhysicalDevicePresentRectanglesKHR);
#undef I
    /* Determine whether this instance has any NVIDIA physical device.
       We check now — before any surfaces are created — so that surface
       creation functions can immediately pass through for non-NVIDIA
       instances.  If EnumeratePhysicalDevices fails or returns zero
       devices we leave passthrough=false (default active) as a safe
       fallback; the missing-entrypoints guard in CreateDevice will catch
       any incompatibility later. */
    if (node->d.EnumeratePhysicalDevices && node->d.GetPhysicalDeviceProperties) {
        uint32_t nphys = 0;
        node->d.EnumeratePhysicalDevices(*pInst, &nphys, NULL);
        VkPhysicalDevice *physdevs = nphys ? calloc(nphys, sizeof(*physdevs)) : NULL;
        if (physdevs) {
            node->d.EnumeratePhysicalDevices(*pInst, &nphys, physdevs);
            bool has_nvidia = false;
            for (uint32_t i = 0; i < nphys && !has_nvidia; i++) {
                VkPhysicalDeviceProperties props = {0};
                node->d.GetPhysicalDeviceProperties(physdevs[i], &props);
                if (props.vendorID == 0x10DE) has_nvidia = true;
            }
            free(physdevs);
            if (!has_nvidia) {
                node->passthrough = true;
                LOG_INFO("CreateInstance: no NVIDIA device found — layer transparent for inst=%p", *pInst);
            }
        }
    }

    inst_insert(node);

    layer_check_disabled();
    LOG_INFO("CreateInstance: inst=%p%s", *pInst, g_layer_disabled ? " (disabled)" : "");
    return VK_SUCCESS;
}

VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL
layer_DestroyInstance(VkInstance inst, const VkAllocationCallbacks *pAlloc) {
    InstNode *node = inst_lookup(dispatch_key(inst));
    if (!node) return;
    node->d.DestroyInstance(inst, pAlloc);
    inst_remove(dispatch_key(inst));
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci,
                    const VkAllocationCallbacks *pAlloc, VkDevice *pDev) {
    VkLayerDeviceCreateInfo *lci = (VkLayerDeviceCreateInfo *)ci->pNext;
    while (lci && !(lci->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                    lci->function == VK_LAYER_LINK_INFO))
        lci = (VkLayerDeviceCreateInfo *)lci->pNext;
    if (!lci) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr next_gipa = lci->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr   next_gdpa = lci->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    lci->u.pLayerInfo = lci->u.pLayerInfo->pNext;

    PFN_vkSetDeviceLoaderData set_data = NULL;
    for (const VkLayerDeviceCreateInfo *c = ci->pNext; c; c = c->pNext)
        if (c->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
            c->function == VK_LOADER_DATA_CALLBACK)
            set_data = c->u.pfnSetDeviceLoaderData;

    /* Vendor check: this layer is designed exclusively for NVIDIA Tegra
       (vendorID 0x10DE).  For any other driver — llvmpipe, Mesa radv,
       etc. — pass through entirely without modifying the extension list
       or tracking the device.  This prevents the layer from injecting
       extensions the driver doesn't support and from crashing on missing
       entrypoints. */
    {
        InstNode *inst_hint = any_inst();

        if (inst_hint && inst_hint->d.GetPhysicalDeviceProperties) {
            VkPhysicalDeviceProperties props = {0};
            inst_hint->d.GetPhysicalDeviceProperties(phys, &props);
            if (props.vendorID != 0x10DE) {
                LOG_INFO("CreateDevice: non-NVIDIA device (vendor=0x%04x, '%s') — layer transparent for this device",
                         props.vendorID, props.deviceName);
                /* Call through with the original (unmodified) extension list.
                   Then create a minimal passthrough DevNode that stores
                   next_gdpa.  This is essential: our GDPA always runs first
                   in the chain, and without a DevNode it would return NULL
                   for non-intercepted functions (e.g. vkGetDeviceQueue),
                   leaving the app with NULL function pointers. */
                PFN_vkCreateDevice next_cd =
                    (PFN_vkCreateDevice)next_gipa(VK_NULL_HANDLE, "vkCreateDevice");
                if (!next_cd) return VK_ERROR_INITIALIZATION_FAILED;
                VkResult r = next_cd(phys, ci, pAlloc, pDev);
                if (r != VK_SUCCESS) return r;

                DevNode *pt = calloc(1, sizeof(*pt));
                if (!pt) return VK_ERROR_OUT_OF_HOST_MEMORY;
                pt->device      = *pDev;
                pt->key         = dispatch_key(*pDev);
                pt->passthrough = true;
                /* Store next_gdpa in d.GetDeviceProcAddr; GDPA uses it to
                   forward all lookups to the next layer for this device. */
                pt->d.GetDeviceProcAddr = next_gdpa;
                dev_insert(pt);
                return VK_SUCCESS;
            }
        }
    }

    /* The application's vkCreateDevice may not enable the extensions we
       depend on for exporting gob_dst_buf's memory as a dma-buf fd for
       FLIP4. Build a modified VkDeviceCreateInfo with them appended if
       not already present, then call through with that. */
    static const char *required[] = {
        "VK_KHR_external_memory",
        "VK_KHR_external_memory_fd",
    };
    static const uint32_t n_required = sizeof(required) / sizeof(required[0]);

    /* Count how many of our required extensions the app didn't already enable. */
    uint32_t to_add = 0;
    bool need[2] = { true, true };
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
        for (uint32_t j = 0; j < n_required; j++) {
            if (need[j] && !strcmp(ci->ppEnabledExtensionNames[i], required[j])) {
                need[j] = false;
            }
        }
    }
    for (uint32_t j = 0; j < n_required; j++) if (need[j]) to_add++;

    VkDeviceCreateInfo modci = *ci;
    const char **new_exts = NULL;
    if (to_add > 0) {
        uint32_t total = ci->enabledExtensionCount + to_add;
        new_exts = malloc(total * sizeof(const char *));
        if (!new_exts) return VK_ERROR_OUT_OF_HOST_MEMORY;
        memcpy(new_exts, ci->ppEnabledExtensionNames,
               ci->enabledExtensionCount * sizeof(const char *));
        uint32_t k = ci->enabledExtensionCount;
        for (uint32_t j = 0; j < n_required; j++) if (need[j]) new_exts[k++] = required[j];
        modci.enabledExtensionCount = total;
        modci.ppEnabledExtensionNames = new_exts;
        LOG_INFO("CreateDevice: appending %u required extensions", to_add);
    }

    PFN_vkCreateDevice next_create = (PFN_vkCreateDevice)next_gipa(VK_NULL_HANDLE, "vkCreateDevice");
    VkResult r = next_create(phys, &modci, pAlloc, pDev);
    if (new_exts) free(new_exts);
    if (r != VK_SUCCESS) {
        LOG_ERR("next CreateDevice failed: %d (extension support missing?)", r);
        return r;
    }

    InstNode *in = any_inst();

    DevNode *node = calloc(1, sizeof(*node));
    if (!node) return VK_ERROR_OUT_OF_HOST_MEMORY;
    node->device = *pDev;
    node->phys = phys;
    node->key = dispatch_key(*pDev);
    node->set_loader_data = set_data;
    if (!set_data) LOG_WARN("CreateDevice: no loader data callback");

#define D(name) node->d.name = (PFN_vk##name)next_gdpa(*pDev, "vk" #name)
    D(GetDeviceProcAddr);
    D(DestroyDevice);
    D(DeviceWaitIdle);
    D(GetDeviceQueue);
    D(QueueSubmit);
    D(QueueSubmit2);
    D(QueueSubmit2KHR);
    D(QueueWaitIdle);
    D(CreateImage);
    D(DestroyImage);
    D(GetImageMemoryRequirements);
    D(GetImageSubresourceLayout);
    D(AllocateMemory);
    D(FreeMemory);
    D(MapMemory);
    D(UnmapMemory);
    D(BindImageMemory);
    D(CreateSemaphore);
    D(DestroySemaphore);
    D(CreateFence);
    D(DestroyFence);
    D(ResetFences);
    D(WaitForFences);
    D(GetFenceStatus);
    D(GetMemoryFdKHR);
    D(CmdPipelineBarrier);
    D(CmdCopyImage);
    D(EndCommandBuffer);
    D(CreateCommandPool);
    D(DestroyCommandPool);
    D(AllocateCommandBuffers);
    D(FreeCommandBuffers);
    D(BeginCommandBuffer);
    D(CreateBuffer);
    D(DestroyBuffer);
    D(GetBufferMemoryRequirements);
    D(BindBufferMemory);
    D(CreateShaderModule);
    D(DestroyShaderModule);
    D(CreateDescriptorSetLayout);
    D(DestroyDescriptorSetLayout);
    D(CreatePipelineLayout);
    D(DestroyPipelineLayout);
    D(CreateComputePipelines);
    D(DestroyPipeline);
    D(CreateDescriptorPool);
    D(DestroyDescriptorPool);
    D(AllocateDescriptorSets);
    D(UpdateDescriptorSets);
    D(CreateImageView);
    D(DestroyImageView);
    D(CmdBindPipeline);
    D(CmdBindDescriptorSets);
    D(CmdDispatch);
    D(CmdPushConstants);
    D(CreateRenderPass);
    /* Vulkan 1.2 render pass v2: core name first, KHR alias as fallback
       for drivers that only expose the extension entrypoint. */
    D(CreateRenderPass2);
    if (!node->d.CreateRenderPass2)
        node->d.CreateRenderPass2 = (PFN_vkCreateRenderPass2)next_gdpa(*pDev, "vkCreateRenderPass2KHR");
    D(CreateRenderPass2KHR);
    if (!node->d.CreateRenderPass2KHR)
        node->d.CreateRenderPass2KHR = node->d.CreateRenderPass2;
    D(CreateSwapchainKHR);
    D(DestroySwapchainKHR);
    D(GetSwapchainImagesKHR);
    D(AcquireNextImageKHR);
    D(QueuePresentKHR);
#undef D

    /* Sanity check: any of these being NULL means the next layer / ICD
       didn't expose them, which means our present path can't function.
       Don't crash — set this device's flag so its swapchain hooks fall
       through to native WSI. Usual for devices that never present, so this
       must not turn the layer off for the program's other devices. */
    if (!node->d.GetMemoryFdKHR || !node->d.CreateSwapchainKHR) {
        LOG_INFO("CreateDevice: no GetMemoryFdKHR (%p) or CreateSwapchainKHR (%p); layer not used for this device",
                 (void*)node->d.GetMemoryFdKHR,
                 (void*)node->d.CreateSwapchainKHR);
        node->no_flip = true;
    }

    if (in) in->d.GetPhysicalDeviceMemoryProperties(phys, &node->memp);

    /* Find the first graphics-capable queue family and cache it. */
    uint32_t nqf = 0;
    if (in) in->d.GetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qfs = nqf ? calloc(nqf, sizeof(*qfs)) : NULL;
    if (in && qfs) in->d.GetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs);
    node->graphics_qfi = 0;
    for (uint32_t i = 0; i < nqf; i++)
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { node->graphics_qfi = i; break; }
    free(qfs);
    node->d.GetDeviceQueue(*pDev, node->graphics_qfi, 0, &node->graphics_queue);
    if (node->graphics_queue) set_loader_data(node, node->graphics_queue);
    pthread_mutex_init(&node->submit_lock, NULL);

    dev_insert(node);
    LOG_INFO("CreateDevice: dev=%p qfi=%u", *pDev, node->graphics_qfi);
    return VK_SUCCESS;
}

VK_LAYER_EXPORT VKAPI_ATTR void VKAPI_CALL
layer_DestroyDevice(VkDevice dev, const VkAllocationCallbacks *pAlloc) {
    DevNode *node = dev_lookup(dispatch_key(dev));
    if (!node) return;
    if (node->passthrough) {
        /* Passthrough device: look up the real DestroyDevice via the stored
           next_gdpa, remove our DevNode, then call through. */
        PFN_vkDestroyDevice real_destroy =
            (PFN_vkDestroyDevice)node->d.GetDeviceProcAddr(dev, "vkDestroyDevice");
        dev_remove(dispatch_key(dev));
        if (real_destroy) real_destroy(dev, pAlloc);
        return;
    }
    node->d.DestroyDevice(dev, pAlloc);
    pthread_mutex_destroy(&node->submit_lock);
    dev_remove(dispatch_key(dev));
}

/* ----------------------------------------------------------------------- */
/* Entrypoint dispatch                                                     */
/* ----------------------------------------------------------------------- */

static PFN_vkVoidFunction layer_intercept_instance(const char *name) {
#define MATCH(n) if (!strcmp(name, "vk" #n)) return (PFN_vkVoidFunction)layer_##n
    MATCH(GetInstanceProcAddr);
    MATCH(CreateInstance);
    MATCH(DestroyInstance);
    MATCH(CreateDevice);
    MATCH(CreateXlibSurfaceKHR);
    MATCH(CreateXcbSurfaceKHR);
    MATCH(DestroySurfaceKHR);
    MATCH(GetPhysicalDeviceSurfaceSupportKHR);
    MATCH(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    MATCH(GetPhysicalDeviceSurfaceFormatsKHR);
    MATCH(GetPhysicalDeviceSurfacePresentModesKHR);
    MATCH(GetPhysicalDeviceSurfaceCapabilities2KHR);
    MATCH(GetPhysicalDeviceSurfaceFormats2KHR);
    MATCH(GetPhysicalDeviceSurfaceCapabilities2EXT);
    MATCH(GetPhysicalDevicePresentRectanglesKHR);
#undef MATCH
    return NULL;
}

static PFN_vkVoidFunction layer_intercept_device(const char *name) {
#define MATCH(n) if (!strcmp(name, "vk" #n)) return (PFN_vkVoidFunction)layer_##n
    MATCH(GetDeviceProcAddr);
    MATCH(DestroyDevice);
    MATCH(CreateSwapchainKHR);
    MATCH(DestroySwapchainKHR);
    MATCH(GetSwapchainImagesKHR);
    MATCH(AcquireNextImageKHR);
    MATCH(QueuePresentKHR);
    MATCH(QueueSubmit);
    MATCH(QueueSubmit2);
    MATCH(QueueSubmit2KHR);
    MATCH(QueueWaitIdle);
    MATCH(DeviceWaitIdle);
    MATCH(WaitForFences);
    MATCH(ResetFences);
    MATCH(CmdPipelineBarrier);
    MATCH(EndCommandBuffer);
    MATCH(CreateRenderPass);
    MATCH(CreateRenderPass2);
    MATCH(CreateRenderPass2KHR);
    MATCH(GetDeviceGroupSurfacePresentModesKHR);
#undef MATCH
    return NULL;
}

/* Functions that not every driver has. Apps take a non-NULL answer as "the
   driver has it", so ours is only returned if the next layer has one too. */
static bool optional_function(const char *name) {
    return !strcmp(name, "vkQueueSubmit2") || !strcmp(name, "vkQueueSubmit2KHR") ||
           !strcmp(name, "vkGetPhysicalDeviceSurfaceCapabilities2EXT") ||
           !strcmp(name, "vkGetPhysicalDevicePresentRectanglesKHR") ||
           !strcmp(name, "vkGetDeviceGroupSurfacePresentModesKHR");
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetDeviceProcAddr(VkDevice dev, const char *name) {
    DevNode *node = dev_lookup(dispatch_key(dev));
    if (!node) return NULL;
    if (node->passthrough) {
        /* Non-NVIDIA passthrough device.  Return the next layer's function
           for everything except what we must still intercept: DestroyDevice
           (to clean up our DevNode) and the functions that take a surface
           (to substitute the real ICD surface handle for our Surface*
           wrapper before forwarding to the ICD). */
        if (!strcmp(name, "vkDestroyDevice"))     return (PFN_vkVoidFunction)layer_DestroyDevice;
        if (!strcmp(name, "vkCreateSwapchainKHR")) return (PFN_vkVoidFunction)layer_CreateSwapchainKHR;
        if (!strcmp(name, "vkGetDeviceGroupSurfacePresentModesKHR") && node->d.GetDeviceProcAddr(dev, name))
            return (PFN_vkVoidFunction)layer_GetDeviceGroupSurfacePresentModesKHR;
        return node->d.GetDeviceProcAddr(dev, name);
    }
    if (optional_function(name) && !node->d.GetDeviceProcAddr(dev, name)) return NULL;
    PFN_vkVoidFunction fn = layer_intercept_device(name);
    if (fn) return fn;
    return node->d.GetDeviceProcAddr(dev, name);
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetInstanceProcAddr(VkInstance inst, const char *name) {
    PFN_vkVoidFunction fn = layer_intercept_instance(name);
    if (!fn) fn = layer_intercept_device(name);
    if (fn && !optional_function(name)) return fn;
    if (!inst) return NULL;
    InstNode *node = inst_lookup(dispatch_key(inst));
    if (!node) return NULL;
    if (fn) return node->d.GetInstanceProcAddr(inst, name) ? fn : NULL;
    return node->d.GetInstanceProcAddr(inst, name);
}

/* ----------------------------------------------------------------------- */
/* Moving to the bottom of the layer chain                                 */
/* ----------------------------------------------------------------------- */

/* This layer replaces vkQueuePresentKHR, so a layer below it (MangoHud, the
   validation layer, ...) never sees a present. The loader orders the implicit
   layers of one folder by readdir(), which differs between installs, so the
   manifest can't put us last.

   Instead the loader gets the top_* functions below. They pass everything on,
   and while the instance and the device are created they append one link to the
   loader's chain, so that the last layer calls layer_CreateInstance and
   layer_CreateDevice where it would have called the driver. If we are last
   already, top_* calls them directly. VK_TEGRA_DC_PRESENT_BOTTOM=0 keeps the
   loader's order. */

typedef struct TopNode {
    struct TopNode *next;
    void *key;
    PFN_vkGetInstanceProcAddr gipa;   /* instances */
    PFN_vkGetDeviceProcAddr   gdpa;   /* devices */
} TopNode;

static TopNode *g_top_nodes;
static pthread_mutex_t g_top_lock = PTHREAD_MUTEX_INITIALIZER;

static void top_insert(TopNode *n) {
    pthread_mutex_lock(&g_top_lock);
    n->next = g_top_nodes;
    g_top_nodes = n;
    pthread_mutex_unlock(&g_top_lock);
}

/* Copies the node with this key to *out; also unlinks and frees it if asked. */
static bool top_find(void *key, TopNode *out, bool take) {
    bool found = false;
    pthread_mutex_lock(&g_top_lock);
    for (TopNode **p = &g_top_nodes; *p; p = &(*p)->next) {
        if ((*p)->key != key) continue;
        TopNode *n = *p;
        *out = *n;
        found = true;
        if (take) { *p = n->next; free(n); }
        break;
    }
    pthread_mutex_unlock(&g_top_lock);
    return found;
}

static bool move_to_bottom(void) {
    const char *e = getenv("VK_TEGRA_DC_PRESENT_BOTTOM");
    return !e || strcmp(e, "0");
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
top_GetInstanceProcAddr(VkInstance inst, const char *name);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
top_GetDeviceProcAddr(VkDevice dev, const char *name);

static VKAPI_ATTR VkResult VKAPI_CALL
top_CreateInstance(const VkInstanceCreateInfo *ci,
                   const VkAllocationCallbacks *pAlloc, VkInstance *pInst) {
    VkLayerInstanceCreateInfo *lci = (VkLayerInstanceCreateInfo *)ci->pNext;
    while (lci && !(lci->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                    lci->function == VK_LAYER_LINK_INFO))
        lci = (VkLayerInstanceCreateInfo *)lci->pNext;
    if (!lci || !lci->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    TopNode *node = calloc(1, sizeof(*node));
    if (!node) return VK_ERROR_OUT_OF_HOST_MEMORY;

    VkLayerInstanceLink *own = lci->u.pLayerInfo, *last = own;
    while (last->pNext) last = last->pNext;

    VkResult r;
    if (last == own || !move_to_bottom()) {
        node->gipa = layer_GetInstanceProcAddr;
        r = layer_CreateInstance(ci, pAlloc, pInst);
    } else {
        VkLayerInstanceLink saved = *last, bottom = *last;
        last->pfnNextGetInstanceProcAddr = layer_GetInstanceProcAddr;
        last->pNext = &bottom;
        node->gipa = own->pfnNextGetInstanceProcAddr;
        lci->u.pLayerInfo = own->pNext;
        PFN_vkCreateInstance next =
            (PFN_vkCreateInstance)node->gipa(VK_NULL_HANDLE, "vkCreateInstance");
        r = next ? next(ci, pAlloc, pInst) : VK_ERROR_INITIALIZATION_FAILED;
        *last = saved;
        LOG_INFO("CreateInstance: moved below the other layers");
    }
    if (r != VK_SUCCESS) { free(node); return r; }
    node->key = dispatch_key(*pInst);
    top_insert(node);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
top_DestroyInstance(VkInstance inst, const VkAllocationCallbacks *pAlloc) {
    TopNode n;
    if (!inst || !top_find(dispatch_key(inst), &n, true)) return;
    PFN_vkDestroyInstance next = (PFN_vkDestroyInstance)n.gipa(inst, "vkDestroyInstance");
    if (next) next(inst, pAlloc);
}

static VKAPI_ATTR VkResult VKAPI_CALL
top_CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci,
                 const VkAllocationCallbacks *pAlloc, VkDevice *pDev) {
    VkLayerDeviceCreateInfo *lci = (VkLayerDeviceCreateInfo *)ci->pNext;
    while (lci && !(lci->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                    lci->function == VK_LAYER_LINK_INFO))
        lci = (VkLayerDeviceCreateInfo *)lci->pNext;
    if (!lci || !lci->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    TopNode *node = calloc(1, sizeof(*node));
    if (!node) return VK_ERROR_OUT_OF_HOST_MEMORY;

    VkLayerDeviceLink *own = lci->u.pLayerInfo, *last = own;
    while (last->pNext) last = last->pNext;

    VkResult r;
    if (last == own || !move_to_bottom()) {
        node->gdpa = layer_GetDeviceProcAddr;
        r = layer_CreateDevice(phys, ci, pAlloc, pDev);
    } else {
        VkLayerDeviceLink saved = *last, bottom = *last;
        last->pfnNextGetInstanceProcAddr = layer_GetInstanceProcAddr;
        last->pfnNextGetDeviceProcAddr   = layer_GetDeviceProcAddr;
        last->pNext = &bottom;
        node->gdpa = own->pfnNextGetDeviceProcAddr;
        PFN_vkGetInstanceProcAddr next_gipa = own->pfnNextGetInstanceProcAddr;
        lci->u.pLayerInfo = own->pNext;
        PFN_vkCreateDevice next =
            (PFN_vkCreateDevice)next_gipa(VK_NULL_HANDLE, "vkCreateDevice");
        r = next ? next(phys, ci, pAlloc, pDev) : VK_ERROR_INITIALIZATION_FAILED;
        *last = saved;
        LOG_INFO("CreateDevice: moved below the other layers");
    }
    if (r != VK_SUCCESS) { free(node); return r; }
    node->key = dispatch_key(*pDev);
    top_insert(node);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
top_DestroyDevice(VkDevice dev, const VkAllocationCallbacks *pAlloc) {
    TopNode n;
    if (!dev || !top_find(dispatch_key(dev), &n, true)) return;
    PFN_vkDestroyDevice next = (PFN_vkDestroyDevice)n.gdpa(dev, "vkDestroyDevice");
    if (next) next(dev, pAlloc);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
top_GetDeviceProcAddr(VkDevice dev, const char *name) {
    TopNode n;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)top_GetDeviceProcAddr;
    if (!strcmp(name, "vkDestroyDevice"))     return (PFN_vkVoidFunction)top_DestroyDevice;
    if (!dev || !top_find(dispatch_key(dev), &n, false)) return NULL;
    return n.gdpa(dev, name);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
top_GetInstanceProcAddr(VkInstance inst, const char *name) {
    TopNode n;
#define MATCH(f) if (!strcmp(name, "vk" #f)) return (PFN_vkVoidFunction)top_##f
    MATCH(GetInstanceProcAddr);
    MATCH(CreateInstance);
    MATCH(DestroyInstance);
    MATCH(CreateDevice);
    MATCH(GetDeviceProcAddr);
    MATCH(DestroyDevice);
#undef MATCH
    if (!inst || !top_find(dispatch_key(inst), &n, false)) return NULL;
    return n.gipa(inst, name);
}

/* ----------------------------------------------------------------------- */
/* Loader negotiation (Vulkan layer interface v2)                          */
/* ----------------------------------------------------------------------- */

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pInterface) {
    if (pInterface->loaderLayerInterfaceVersion < 2) return VK_ERROR_INITIALIZATION_FAILED;
    pInterface->loaderLayerInterfaceVersion = 2;
    /* Wire negotiate to our INTERNAL (hidden) GIPA/GDPA, not the public
       wrappers. The public wrappers are no longer exported by symbol; this
       eliminates any chance of the loader's ICD-load path dlsym-ing our
       symbol and re-entering us. The loader doesn't need the public symbol
       in interface v2 — it stores these function pointers and calls them
       directly. */
    pInterface->pfnGetInstanceProcAddr      = top_GetInstanceProcAddr;
    pInterface->pfnGetDeviceProcAddr        = top_GetDeviceProcAddr;
    pInterface->pfnGetPhysicalDeviceProcAddr = NULL;
    layer_log_init();

    /* Loud one-time banner so a tester running an older cached binary can spot
       the version mismatch immediately. Bump when the layer's behaviour changes. */
    fprintf(stderr, "[" LAYER_NAME "] loaded, build %s %s (negotiated interface v2)\n",
            __DATE__, __TIME__);
    return VK_SUCCESS;
}
