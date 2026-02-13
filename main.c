/*
 * FLUX CLI Application
 *
 * Command-line interface for FLUX.2 klein 4B image generation.
 *
 * Usage:
 *   flux -d model/ -p "prompt" -o output.png [options]
 *
 * Options:
 *   -d, --dir PATH        Path to model directory (safetensors)
 *   -p, --prompt TEXT     Text prompt for generation
 *   -o, --output PATH     Output image path
 *   -W, --width N         Output width (default: 256)
 *   -H, --height N        Output height (default: 256)
 *   -s, --steps N         Number of sampling steps (default: 4)
 *   -S, --seed N          Random seed (-1 for random)
 *   -i, --input PATH      Input image for img2img
 *   -q, --quiet           No output, just generate
 *   -v, --verbose         Extra detailed output
 *   -h, --help            Show help
 */

#include "flux.h"
#include "flux_kernels.h"
#include "flux_cli.h"
#include "terminals.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>
#include <time.h>
#include <ctype.h>
#include <sys/time.h>
#include <unistd.h>

#ifdef USE_METAL
#include "flux_metal.h"
#endif

#ifdef USE_BLAS
#ifdef __APPLE__
#include <sys/sysctl.h>
#else
/* OpenBLAS introspection functions */
extern int openblas_get_num_threads(void);
extern int openblas_get_num_procs(void);
extern char *openblas_get_corename(void);
extern char *openblas_get_config(void);
extern void openblas_set_num_threads(int num_threads);
#endif
#endif

/* ========================================================================
 * Verbosity Levels
 * ======================================================================== */

typedef enum {
    OUTPUT_QUIET = 0,    /* No output */
    OUTPUT_NORMAL = 1,   /* Progress and essential info */
    OUTPUT_VERBOSE = 2   /* Detailed debugging info */
} output_level_t;

static output_level_t output_level = OUTPUT_NORMAL;

/* ========================================================================
 * CLI Progress Callbacks
 * ======================================================================== */

static int cli_current_step = 0;
static int cli_legend_printed = 0;
static term_graphics_proto cli_graphics_proto = TERM_PROTO_NONE;

/* Called at the start of each sampling step */
static void cli_step_callback(int step, int total) {
    if (output_level == OUTPUT_QUIET) return;

    /* Print legend before first step */
    if (!cli_legend_printed) {
        fprintf(stderr, "Denoising (d=double block, s=single blocks, F=final):\n");
        cli_legend_printed = 1;
    }

    /* Print newline to end previous step's progress (if any) */
    if (cli_current_step > 0) {
        fprintf(stderr, "\n");
    }
    cli_current_step = step;
    fprintf(stderr, "  Step %d/%d ", step, total);
    fflush(stderr);
}

/* Called for each substep within transformer forward */
static void cli_substep_callback(flux_substep_type_t type, int index, int total) {
    if (output_level == OUTPUT_QUIET) return;
    (void)total;

    switch (type) {
        case FLUX_SUBSTEP_DOUBLE_BLOCK:
            fputc('d', stderr);
            break;
        case FLUX_SUBSTEP_SINGLE_BLOCK:
            /* Print 's' every 5 single blocks to avoid too much output */
            if ((index + 1) % 5 == 0) {
                fputc('s', stderr);
            }
            break;
        case FLUX_SUBSTEP_FINAL_LAYER:
            fputc('F', stderr);
            break;
    }
    fflush(stderr);
}

/* Track phase timing (wall-clock) */
static struct timeval cli_phase_start_tv;
static const char *cli_current_phase = NULL;

/* Called at phase boundaries (encoding text, decoding image, etc.) */
static void cli_phase_callback(const char *phase, int done) {
    if (output_level == OUTPUT_QUIET) return;

    if (!done) {
        /* If we were showing step progress, end that line first */
        if (cli_current_step > 0) {
            fprintf(stderr, "\n");
            cli_current_step = 0;
        }

        /* Phase starting */
        cli_current_phase = phase;
        gettimeofday(&cli_phase_start_tv, NULL);

        /* Capitalize first letter for display */
        char display[64];
        strncpy(display, phase, sizeof(display) - 1);
        display[sizeof(display) - 1] = '\0';
        if (display[0] >= 'a' && display[0] <= 'z') {
            display[0] -= 32;
        }

        fprintf(stderr, "%s...", display);
        fflush(stderr);
    } else {
        /* Phase finished */
        struct timeval now;
        gettimeofday(&now, NULL);
        double elapsed = (now.tv_sec - cli_phase_start_tv.tv_sec) +
                         (now.tv_usec - cli_phase_start_tv.tv_usec) / 1000000.0;
        fprintf(stderr, " done (%.1fs)\n", elapsed);
        cli_current_phase = NULL;
    }
}

/* Set up CLI progress callbacks */
/* Step image callback - display intermediate images in terminal */
static void cli_step_image_callback(int step, int total, const flux_image *img) {
    (void)total;
    fprintf(stderr, "\n[Step %d]\n", step);
    terminal_display_image(img, cli_graphics_proto);
}

static void cli_setup_progress(void) {
    cli_current_step = 0;
    cli_legend_printed = 0;
    cli_current_phase = NULL;
    flux_step_callback = cli_step_callback;
    flux_substep_callback = cli_substep_callback;
    flux_phase_callback = cli_phase_callback;
}

/* Clean up after generation (print final newline) */
static void cli_finish_progress(void) {
    if (cli_current_step > 0) {
        fprintf(stderr, "\n");
        cli_current_step = 0;
    }
    flux_step_callback = NULL;
    flux_substep_callback = NULL;
    flux_phase_callback = NULL;
}

/* ========================================================================
 * Timing Helper (wall-clock time)
 * ======================================================================== */

static struct timeval timer_start_tv;

static void timer_begin(void) {
    gettimeofday(&timer_start_tv, NULL);
}

static double timer_end(void) {
    struct timeval now;
    gettimeofday(&now, NULL);
    return (now.tv_sec - timer_start_tv.tv_sec) +
           (now.tv_usec - timer_start_tv.tv_usec) / 1000000.0;
}

/* ========================================================================
 * Output Helpers
 * ======================================================================== */

/* Print if not quiet */
#define LOG_NORMAL(...) do { if (output_level >= OUTPUT_NORMAL) fprintf(stderr, __VA_ARGS__); } while(0)

/* Print only in verbose mode */
#define LOG_VERBOSE(...) do { if (output_level >= OUTPUT_VERBOSE) fprintf(stderr, __VA_ARGS__); } while(0)

static char *trim_whitespace(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    if (*s == '\0') return s;
    char *end = s + strlen(s) - 1;
    while (end > s && isspace((unsigned char)*end)) {
        *end = '\0';
        end--;
    }
    return s;
}

/* ========================================================================
 * Usage and Help
 * ======================================================================== */

/* Default values */
#define DEFAULT_WIDTH 256
#define DEFAULT_HEIGHT 256
#define DEFAULT_STEPS 4
#define MAX_INPUT_IMAGES 16

static void print_usage(const char *prog) {
    fprintf(stderr, "FLUX.2 klein - Pure C Image Generation\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", prog);
    fprintf(stderr, "Required (generation):\n");
    fprintf(stderr, "  -d, --dir PATH        Path to model directory\n");
    fprintf(stderr, "  -p, --prompt TEXT     Text prompt for generation\n");
    fprintf(stderr, "  -o, --output PATH     Output image path (.png, .ppm)\n\n");
    fprintf(stderr, "Required (latent encode mode):\n");
    fprintf(stderr, "  -d, --dir PATH        Path to model directory\n");
    fprintf(stderr, "  -i, --input PATH      Source image\n");
    fprintf(stderr, "      --encode-latent PATH  Output latent file\n\n");
    fprintf(stderr, "Generation options:\n");
    fprintf(stderr, "  -W, --width N         Output width (default: %d)\n", DEFAULT_WIDTH);
    fprintf(stderr, "  -H, --height N        Output height (default: %d)\n", DEFAULT_HEIGHT);
    fprintf(stderr, "  -s, --steps N         Sampling steps (default: auto, 4 distilled / 50 base)\n");
    fprintf(stderr, "  -g, --guidance N      CFG guidance scale (default: auto, 1.0 distilled / 4.0 base)\n");
    fprintf(stderr, "  -S, --seed N          Random seed (-1 for random)\n");
    fprintf(stderr, "      --linear          Use linear timestep schedule (default: shifted sigmoid)\n");
    fprintf(stderr, "      --power           Use power curve timestep schedule (default alpha: 2.0)\n");
    fprintf(stderr, "      --power-alpha N   Set power schedule exponent (default: 2.0)\n\n");
    fprintf(stderr, "Model options:\n");
    fprintf(stderr, "      --base            Force base model mode (undistilled, CFG enabled)\n\n");
    fprintf(stderr, "Reference images (img2img / multi-reference):\n");
    fprintf(stderr, "  -i, --input PATH      Reference image (can specify up to %d)\n", MAX_INPUT_IMAGES);
    fprintf(stderr, "                        Multiple -i flags combine images via in-context conditioning\n\n");
    fprintf(stderr, "  --input-latent PATH   Reference latent file (from --encode-latent)\n");
    fprintf(stderr, "  --encode-latent PATH  Encode first --input image to latent file and exit\n\n");
    fprintf(stderr, "Latent walk (VAE-only interpolation between two images):\n");
    fprintf(stderr, "  --latent-walk N       Generate N slerp-interpolated frames between two inputs\n");
    fprintf(stderr, "                        Inputs: two -i images or .flxlat files\n");
    fprintf(stderr, "                        Output: -o pattern with %%d (e.g., frame_%%03d.png)\n\n");
    fprintf(stderr, "Latent grid (2D interpolation sprite sheet):\n");
    fprintf(stderr, "  --latent-grid WxH     Generate WxH grid of bilinear-slerp-interpolated cells\n");
    fprintf(stderr, "  --latent-grid N       Same as NxN (square grid)\n");
    fprintf(stderr, "                        Inputs: 3 or 4 -i images/flxlat (corners A,B,C[,D])\n");
    fprintf(stderr, "                        Layout: A=top-left, B=top-right, C=bottom-left, D=bottom-right\n");
    fprintf(stderr, "                        3 inputs: D is synthesized (parallelogram completion)\n");
    fprintf(stderr, "                        Output: single sprite sheet PNG\n\n");
    fprintf(stderr, "Style morph daemon options:\n");
    fprintf(stderr, "      --morph-daemon            Start 5-anchor morph daemon (stdin commands)\n");
    fprintf(stderr, "      --anchor-center-latent P  Center anchor latent (.flxlat)\n");
    fprintf(stderr, "      --anchor-tl-latent P      Top-left anchor latent (.flxlat)\n");
    fprintf(stderr, "      --anchor-tr-latent P      Top-right anchor latent (.flxlat)\n");
    fprintf(stderr, "      --anchor-bl-latent P      Bottom-left anchor latent (.flxlat)\n");
    fprintf(stderr, "      --anchor-br-latent P      Bottom-right anchor latent (.flxlat)\n");
    fprintf(stderr, "      --morph-beta N            Center stickiness exponent (default: 3.0)\n");
    fprintf(stderr, "      --preview-width N         Preview width (default: min(render, 512))\n");
    fprintf(stderr, "      --preview-height N        Preview height (default: min(render, 512))\n");
    fprintf(stderr, "      --preview-steps N         Preview steps (default: 4 distilled / 10 base)\n");
    fprintf(stderr, "      --preview-guidance N      Preview guidance (default: model auto)\n\n");
    fprintf(stderr, "Output options:\n");
    fprintf(stderr, "  -q, --quiet           Silent mode, no output\n");
    fprintf(stderr, "  -v, --verbose         Detailed output\n");
    fprintf(stderr, "      --show            Display image in terminal (auto-detects Kitty/Ghostty/iTerm2/WezTerm/Konsole)\n");
    fprintf(stderr, "      --show-steps      Display each denoising step (slower)\n");
    fprintf(stderr, "      --zoom N          Terminal image zoom factor (default: 2 for Retina)\n\n");
    fprintf(stderr, "Other options:\n");
    fprintf(stderr, "  -e, --embeddings PATH Load pre-computed text embeddings\n");
    fprintf(stderr, "  -m, --mmap            Use memory-mapped weights (default, fastest on MPS)\n");
    fprintf(stderr, "      --no-mmap         Disable mmap, load all weights upfront\n");
    fprintf(stderr, "      --no-license-info Suppress non-commercial license warning\n");
    fprintf(stderr, "      --blas-threads N  Set number of BLAS threads (OpenBLAS only)\n");
    fprintf(stderr, "  -h, --help            Show this help\n\n");
    fprintf(stderr, "Examples:\n");
    fprintf(stderr, "  %s -d model/ -p \"a cat on a rainbow\" -o cat.png\n", prog);
    fprintf(stderr, "  %s -d model/ -p \"oil painting\" -i photo.png -o art.png\n", prog);
    fprintf(stderr, "  %s -d model/ -p \"combine them\" -i car.png -i beach.png -o result.png\n", prog);
    fprintf(stderr, "  %s -d model/ -i photo.png --encode-latent photo.flxlat\n", prog);
    fprintf(stderr, "  %s -d model/ -p \"oil painting\" --input-latent photo.flxlat -o art.png\n", prog);
    fprintf(stderr, "  %s -d model/ --morph-daemon --anchor-center-latent c.flxlat \\\n", prog);
    fprintf(stderr, "      --anchor-tl-latent tl.flxlat --anchor-tr-latent tr.flxlat \\\n");
    fprintf(stderr, "      --anchor-bl-latent bl.flxlat --anchor-br-latent br.flxlat\n");
    fprintf(stderr, "  %s -d model/ --latent-walk 10 -i a.png -i b.png -o /tmp/frame_%%03d.png\n", prog);
    fprintf(stderr, "  %s -d model/ --latent-walk 30 -i a.flxlat -i b.flxlat -o /tmp/walk.png\n", prog);
    fprintf(stderr, "  %s -d model/ --latent-grid 5x5 -i a.png -i b.png -i c.png -o /tmp/grid.png\n", prog);
    fprintf(stderr, "  %s -d model/ --latent-grid 3 -i tl.flxlat -i tr.flxlat -i bl.flxlat -i br.flxlat -o grid.png\n", prog);
}

/* ========================================================================
 * Main
 * ======================================================================== */

int main(int argc, char *argv[]) {
#ifdef USE_METAL
    flux_metal_init();
#endif

    /* Command line options */
    static struct option long_options[] = {
        {"dir",        required_argument, 0, 'd'},
        {"prompt",     required_argument, 0, 'p'},
        {"output",     required_argument, 0, 'o'},
        {"width",      required_argument, 0, 'W'},
        {"height",     required_argument, 0, 'H'},
        {"steps",      required_argument, 0, 's'},
        {"guidance",   required_argument, 0, 'g'},
        {"seed",       required_argument, 0, 'S'},
        {"input",      required_argument, 0, 'i'},
        {"embeddings", required_argument, 0, 'e'},
        {"noise",      required_argument, 0, 'n'},
        {"input-latent", required_argument, 0, 260},
        {"encode-latent", required_argument, 0, 261},
        {"morph-daemon", no_argument,      0, 262},
        {"anchor-center-latent", required_argument, 0, 263},
        {"anchor-tl-latent", required_argument, 0, 264},
        {"anchor-tr-latent", required_argument, 0, 265},
        {"anchor-bl-latent", required_argument, 0, 266},
        {"anchor-br-latent", required_argument, 0, 267},
        {"preview-width", required_argument, 0, 268},
        {"preview-height", required_argument, 0, 269},
        {"preview-steps", required_argument, 0, 270},
        {"preview-guidance", required_argument, 0, 271},
        {"morph-beta", required_argument, 0, 272},
        {"latent-walk", required_argument, 0, 273},
        {"latent-grid", required_argument, 0, 274},
        {"quiet",      no_argument,       0, 'q'},
        {"verbose",    no_argument,       0, 'v'},
        {"help",       no_argument,       0, 'h'},
        {"version",    no_argument,       0, 'V'},
        {"mmap",       no_argument,       0, 'm'},
        {"no-mmap",    no_argument,       0, 'M'},
        {"show",       no_argument,       0, 'k'},
        {"show-steps", no_argument,       0, 'K'},
        {"zoom",       required_argument, 0, 'z'},
        {"base",       no_argument,       0, 'B'},
        {"linear",     no_argument,       0, 'L'},
        {"power",      no_argument,       0, 256},
        {"power-alpha",required_argument, 0, 257},
        {"debug-py",   no_argument,       0, 'D'},
        {"no-license-info", no_argument, 0, 258},
        {"blas-threads",required_argument, 0, 259},
        {0, 0, 0, 0}
    };

    /* Parse arguments */
    char *model_dir = NULL;
    char *prompt = NULL;
    char *output_path = NULL;
    char *input_paths[MAX_INPUT_IMAGES] = {NULL};
    int num_inputs = 0;
    char *embeddings_path = NULL;
    char *noise_path = NULL;
    char *input_latent_path = NULL;
    char *encode_latent_path = NULL;
    int morph_daemon = 0;
    char *anchor_center_latent_path = NULL;
    char *anchor_tl_latent_path = NULL;
    char *anchor_tr_latent_path = NULL;
    char *anchor_bl_latent_path = NULL;
    char *anchor_br_latent_path = NULL;
    int preview_width = 0;
    int preview_height = 0;
    int preview_steps = 0;
    float preview_guidance = 0.0f;
    float morph_beta = 3.0f;
    int latent_walk_frames = 0;
    int latent_grid_w = 0, latent_grid_h = 0;

    flux_params params = {
        .width = DEFAULT_WIDTH,
        .height = DEFAULT_HEIGHT,
        .num_steps = 0,   /* 0 = auto from model type */
        .seed = -1,
        .guidance = 0.0f, /* 0 = auto from model type */
        .power_alpha = 2.0f
    };

    int width_set = 0, height_set = 0, steps_set = 0;
    int use_mmap = 1;  /* mmap is default (fastest on MPS) */
    int show_image = 0;
    int show_steps = 0;
    int debug_py = 0;
    int force_base = 0;
    int no_license_info = 0;
    int blas_threads = 0; (void)blas_threads;
    term_graphics_proto graphics_proto = detect_terminal_graphics();

    int opt;
    while ((opt = getopt_long(argc, argv, "d:p:o:W:H:s:g:S:i:t:e:n:qvhVmMD",
                              long_options, NULL)) != -1) {
        switch (opt) {
            case 'd': model_dir = optarg; break;
            case 'p': prompt = optarg; break;
            case 'o': output_path = optarg; break;
            case 'W': params.width = atoi(optarg); width_set = 1; break;
            case 'H': params.height = atoi(optarg); height_set = 1; break;
            case 's': params.num_steps = atoi(optarg); steps_set = 1; break;
            case 'g': params.guidance = atof(optarg); break;
            case 'S': params.seed = atoll(optarg); break;
            case 'i':
                if (num_inputs < MAX_INPUT_IMAGES) {
                    input_paths[num_inputs++] = optarg;
                } else {
                    fprintf(stderr, "Warning: Maximum %d input images supported\n", MAX_INPUT_IMAGES);
                }
                break;
            case 'e': embeddings_path = optarg; break;
            case 'n': noise_path = optarg; break;
            case 260: input_latent_path = optarg; break;
            case 261: encode_latent_path = optarg; break;
            case 262: morph_daemon = 1; break;
            case 263: anchor_center_latent_path = optarg; break;
            case 264: anchor_tl_latent_path = optarg; break;
            case 265: anchor_tr_latent_path = optarg; break;
            case 266: anchor_bl_latent_path = optarg; break;
            case 267: anchor_br_latent_path = optarg; break;
            case 268: preview_width = atoi(optarg); break;
            case 269: preview_height = atoi(optarg); break;
            case 270: preview_steps = atoi(optarg); break;
            case 271: preview_guidance = atof(optarg); break;
            case 272: morph_beta = atof(optarg); break;
            case 273: latent_walk_frames = atoi(optarg); break;
            case 274:
                if (strchr(optarg, 'x')) {
                    sscanf(optarg, "%dx%d", &latent_grid_w, &latent_grid_h);
                } else {
                    latent_grid_w = latent_grid_h = atoi(optarg);
                }
                break;
            case 'q': output_level = OUTPUT_QUIET; break;
            case 'v': output_level = OUTPUT_VERBOSE; flux_verbose = 1; break;
            case 'h': print_usage(argv[0]); return 0;
            case 'V':
                fprintf(stderr, "FLUX.2 klein v1.0.0\n");
                return 0;
            case 'm': use_mmap = 1; break;
            case 'M': use_mmap = 0; break;
            case 'k': show_image = 1; break;
            case 'K': show_steps = 1; break;
            case 'z': terminal_set_zoom(atoi(optarg)); break;
            case 'B': force_base = 1; break;
            case 'L': params.linear_schedule = 1; break;
            case 256: params.power_schedule = 1; break;
            case 257: params.power_alpha = atof(optarg); params.power_schedule = 1; break;
            case 258: no_license_info = 1; break;
            case 'D': debug_py = 1; break;
            case 259: blas_threads = atoi(optarg); break;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    /* BLAS: apply thread setting regardless of quiet mode */
#if defined(USE_BLAS) && !defined(USE_METAL) && !defined(__APPLE__)
    if (blas_threads > 0) openblas_set_num_threads(blas_threads);
#endif

    /* Backend banner (suppressed by --quiet) */
    if (output_level != OUTPUT_QUIET) {
#ifdef USE_METAL
        if (flux_metal_available()) {
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            char cpu_brand[128] = "Apple Silicon";
            size_t len = sizeof(cpu_brand);
            sysctlbyname("machdep.cpu.brand_string", cpu_brand, &len, NULL, 0);
            fprintf(stderr, "MPS: Metal GPU | %s | %ld cores\n", cpu_brand, ncpu);
        }
#elif defined(USE_BLAS)
#ifdef __APPLE__
        {
            char cpu_brand[128] = "Apple Silicon";
            size_t len = sizeof(cpu_brand);
            sysctlbyname("machdep.cpu.brand_string", cpu_brand, &len, NULL, 0);
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            fprintf(stderr, "BLAS: Accelerate | %s | %ld cores\n", cpu_brand, ncpu);
            if (blas_threads > 0)
                fprintf(stderr, "Warning: --blas-threads ignored (Accelerate manages threading automatically)\n");
        }
#else
        fprintf(stderr, "BLAS: OpenBLAS | %s | %d threads / %d procs\n",
                openblas_get_corename(),
                openblas_get_num_threads(),
                openblas_get_num_procs());
        fprintf(stderr, "      %s\n", openblas_get_config());
#endif
#else
        fprintf(stderr, "Generic: Pure C backend (no acceleration)\n");
#endif
    }

    /* Validate required arguments */
    if (!model_dir) {
        fprintf(stderr, "Error: Model directory (-d) is required\n\n");
        print_usage(argv[0]);
        return 1;
    }

    int encode_only_mode = (encode_latent_path != NULL);
    int morph_mode = morph_daemon;
    int walk_mode = (latent_walk_frames > 0);
    int grid_mode = (latent_grid_w > 0 && latent_grid_h > 0);

    /* Interactive mode: -d provided but no generation or latent mode args. */
    int interactive_mode = (!prompt && !embeddings_path && !output_path &&
                            !debug_py && !input_latent_path && !encode_only_mode &&
                            !morph_mode && !walk_mode && !grid_mode);

    if (input_latent_path && num_inputs > 0) {
        fprintf(stderr, "Error: --input-latent cannot be used with --input (-i)\n");
        return 1;
    }

    if (encode_only_mode) {
        if (num_inputs != 1) {
            fprintf(stderr, "Error: --encode-latent requires exactly one --input image\n");
            return 1;
        }
        if ((width_set && !height_set) || (!width_set && height_set)) {
            fprintf(stderr, "Error: --encode-latent requires both --width and --height when resizing\n");
            return 1;
        }
        if (output_path || prompt || embeddings_path || noise_path ||
            input_latent_path || debug_py) {
            fprintf(stderr, "Error: --encode-latent is an encode-only mode and cannot be combined with generation options\n");
            return 1;
        }
    }

    if (morph_mode) {
        if (!anchor_center_latent_path || !anchor_tl_latent_path ||
            !anchor_tr_latent_path || !anchor_bl_latent_path ||
            !anchor_br_latent_path) {
            fprintf(stderr, "Error: --morph-daemon requires all 5 anchor latent paths\n");
            return 1;
        }
        if (num_inputs > 0 || input_latent_path || encode_only_mode ||
            embeddings_path || noise_path || output_path || debug_py) {
            fprintf(stderr, "Error: --morph-daemon cannot be combined with other input/output modes\n");
            return 1;
        }
        if (morph_beta <= 0.0f) {
            fprintf(stderr, "Error: --morph-beta must be > 0\n");
            return 1;
        }
        if (preview_width < 0 || preview_height < 0 || preview_steps < 0) {
            fprintf(stderr, "Error: preview parameters must be non-negative\n");
            return 1;
        }
    }

    if (walk_mode) {
        if (num_inputs != 2) {
            fprintf(stderr, "Error: --latent-walk requires exactly two -i inputs (images or .flxlat files)\n");
            return 1;
        }
        if (!output_path) {
            fprintf(stderr, "Error: --latent-walk requires -o output path pattern (e.g., frame_%%03d.png)\n");
            return 1;
        }
        if (latent_walk_frames < 2) {
            fprintf(stderr, "Error: --latent-walk requires at least 2 frames\n");
            return 1;
        }
        if (encode_only_mode || morph_mode || prompt || embeddings_path ||
            input_latent_path || debug_py) {
            fprintf(stderr, "Error: --latent-walk cannot be combined with other generation modes\n");
            return 1;
        }
    }

    if (grid_mode) {
        if (num_inputs < 3 || num_inputs > 4) {
            fprintf(stderr, "Error: --latent-grid requires 3 or 4 -i inputs (images or .flxlat files)\n");
            fprintf(stderr, "  3 inputs: A (top-left), B (top-right), C (bottom-left) — 4th corner synthesized\n");
            fprintf(stderr, "  4 inputs: A (top-left), B (top-right), C (bottom-left), D (bottom-right)\n");
            return 1;
        }
        if (!output_path) {
            fprintf(stderr, "Error: --latent-grid requires -o output path\n");
            return 1;
        }
        if (latent_grid_w < 2 || latent_grid_h < 2) {
            fprintf(stderr, "Error: --latent-grid requires at least 2x2\n");
            return 1;
        }
        if (encode_only_mode || morph_mode || walk_mode || prompt ||
            embeddings_path || input_latent_path || debug_py) {
            fprintf(stderr, "Error: --latent-grid cannot be combined with other generation modes\n");
            return 1;
        }
    }

    if (!interactive_mode && !encode_only_mode && !morph_mode && !walk_mode &&
        !grid_mode) {
        if (!prompt && !embeddings_path && !debug_py) {
            fprintf(stderr, "Error: Prompt (-p) or embeddings file (-e) is required\n\n");
            print_usage(argv[0]);
            return 1;
        }
        if (!output_path) {
            fprintf(stderr, "Error: Output path (-o) is required\n\n");
            print_usage(argv[0]);
            return 1;
        }
    }

    /* Validate parameters */
    if (params.width < 64 || params.width > 4096) {
        fprintf(stderr, "Error: Width must be between 64 and 4096\n");
        return 1;
    }
    if (params.height < 64 || params.height > 4096) {
        fprintf(stderr, "Error: Height must be between 64 and 4096\n");
        return 1;
    }
    if (steps_set && (params.num_steps < 1 || params.num_steps > FLUX_MAX_STEPS)) {
        fprintf(stderr, "Error: Steps must be between 1 and %d\n", FLUX_MAX_STEPS);
        return 1;
    }

    /* Set seed */
    int64_t actual_seed;
    if (params.seed >= 0) {
        actual_seed = params.seed;
    } else {
        actual_seed = (int64_t)time(NULL);
    }
    flux_set_seed(actual_seed);
    LOG_NORMAL("Seed: %lld\n", (long long)actual_seed);

    /* Verbose header */
    LOG_VERBOSE("FLUX.2 klein Image Generator\n");
    LOG_VERBOSE("================================\n");
    LOG_VERBOSE("Model: %s\n", model_dir);
    if (prompt) LOG_VERBOSE("Prompt: %s\n", prompt);
    if (output_path) LOG_VERBOSE("Output: %s\n", output_path);
    LOG_VERBOSE("Size: %dx%d\n", params.width, params.height);
    LOG_VERBOSE("Steps: %d\n", params.num_steps);
    if (input_latent_path) LOG_VERBOSE("Input latent: %s\n", input_latent_path);
    if (encode_latent_path) LOG_VERBOSE("Encode latent output: %s\n", encode_latent_path);
    if (morph_mode) {
        LOG_VERBOSE("Morph daemon: enabled\n");
        LOG_VERBOSE("  center=%s\n", anchor_center_latent_path);
        LOG_VERBOSE("  tl=%s\n", anchor_tl_latent_path);
        LOG_VERBOSE("  tr=%s\n", anchor_tr_latent_path);
        LOG_VERBOSE("  bl=%s\n", anchor_bl_latent_path);
        LOG_VERBOSE("  br=%s\n", anchor_br_latent_path);
    }
    if (num_inputs > 0) {
        LOG_VERBOSE("Input images: %d\n", num_inputs);
        for (int i = 0; i < num_inputs; i++) {
            LOG_VERBOSE("  [%d] %s\n", i + 1, input_paths[i]);
        }
    }
    LOG_VERBOSE("\n");

    /* Load model (VAE only at startup, other components loaded on-demand) */
    LOG_NORMAL("Loading VAE...");
    if (output_level >= OUTPUT_NORMAL) fflush(stderr);
    timer_begin();

    flux_ctx *ctx = flux_load_dir(model_dir);
    if (!ctx) {
        fprintf(stderr, "\nError: Failed to load model: %s\n", flux_get_error());
        return 1;
    }

    /* Enable mmap mode if requested (reduces memory, slower inference) */
    if (use_mmap) {
        flux_set_mmap(ctx, 1);
        LOG_VERBOSE("  Using mmap mode for text encoder (lower memory)\n");
    }

    /* Override model type if --base was specified */
    if (force_base) {
        flux_set_base_mode(ctx);
    }

    /* Resolve auto-parameters now that we know the model type */
    if (!steps_set || params.num_steps <= 0) {
        params.num_steps = flux_is_distilled(ctx) ? 4 : 50;
    }
    if (params.guidance <= 0) {
        params.guidance = flux_is_distilled(ctx) ? 1.0f : 4.0f;
    }

    double load_time = timer_end();
    LOG_NORMAL(" done (%.1fs)\n", load_time);
    LOG_NORMAL("Model: %s\n", flux_model_info(ctx));

    /* Non-commercial license warning for 9B model */
    if (flux_is_non_commercial(ctx) && !no_license_info
        && output_level != OUTPUT_QUIET) {
        fprintf(stderr,
            "\nNOTE: This model is released under a NON COMMERCIAL LICENSE.\n"
            "The output can only be used under the terms of the\n"
            "FLUX non-commercial license:\n"
            "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md\n"
            "(use --no-license-info to suppress this message)\n\n");
    }

    /* Interactive mode: start REPL */
    if (interactive_mode) {
        int rc = flux_cli_run(ctx, model_dir);
        flux_free(ctx);
        return rc;
    }

    if (encode_only_mode) {
        LOG_NORMAL("Encoding latent from %s...", input_paths[0]);
        if (output_level >= OUTPUT_NORMAL) fflush(stderr);
        timer_begin();

        flux_image *input = flux_image_load(input_paths[0]);
        if (!input) {
            fprintf(stderr, "\nError: Failed to load input image: %s\n", input_paths[0]);
            flux_free(ctx);
            return 1;
        }

        int encode_w = input->width;
        int encode_h = input->height;
        if (width_set && height_set) {
            encode_w = params.width;
            encode_h = params.height;

            if (encode_w > FLUX_VAE_MAX_DIM || encode_h > FLUX_VAE_MAX_DIM) {
                float scale = (float)FLUX_VAE_MAX_DIM /
                              (encode_w > encode_h ? encode_w : encode_h);
                encode_w = (int)(encode_w * scale);
                encode_h = (int)(encode_h * scale);
            }
            encode_w = (encode_w / 16) * 16;
            encode_h = (encode_h / 16) * 16;
            if (encode_w < 64 || encode_h < 64) {
                fprintf(stderr, "\nError: Encoded latent source size too small after alignment (%dx%d)\n",
                        encode_w, encode_h);
                flux_image_free(input);
                flux_free(ctx);
                return 1;
            }
        }

        flux_image *img_to_encode = input;
        flux_image *resized = NULL;
        if (input->width != encode_w || input->height != encode_h) {
            resized = flux_image_resize(input, encode_w, encode_h);
            if (!resized) {
                fprintf(stderr, "\nError: Failed to resize input image to %dx%d\n", encode_w, encode_h);
                flux_image_free(input);
                flux_free(ctx);
                return 1;
            }
            img_to_encode = resized;
        }

        int latent_h = 0, latent_w = 0;
        float *latent = flux_encode_image(ctx, img_to_encode, &latent_h, &latent_w);
        if (resized) flux_image_free(resized);
        flux_image_free(input);
        if (!latent) {
            fprintf(stderr, "\nError: Failed to encode image: %s\n", flux_get_error());
            flux_free(ctx);
            return 1;
        }

        if (flux_save_latent(encode_latent_path, latent, latent_h, latent_w) != 0) {
            fprintf(stderr, "\nError: Failed to save latent: %s\n", flux_get_error());
            free(latent);
            flux_free(ctx);
            return 1;
        }

        LOG_NORMAL(" done (%.1fs)\n", timer_end());
        LOG_NORMAL("Saved latent %s (%dx%d latent, %dx%d image)\n",
                   encode_latent_path, latent_w, latent_h, latent_w * 16, latent_h * 16);

        free(latent);
        flux_free(ctx);
#ifdef USE_METAL
        flux_metal_cleanup();
#endif
        return 0;
    }

    if (morph_mode) {
        int rc = 0;
        int anchor_h = 0, anchor_w = 0;
        int h = 0, w = 0;
        float *anchor_center = NULL;
        float *anchor_tl = NULL;
        float *anchor_tr = NULL;
        float *anchor_bl = NULL;
        float *anchor_br = NULL;
        float *mixed_latent = NULL;
        size_t latent_count = 0;
        char prompt_buf[2048];
        flux_params preview_params = params;

        if (prompt) {
            strncpy(prompt_buf, prompt, sizeof(prompt_buf) - 1);
            prompt_buf[sizeof(prompt_buf) - 1] = '\0';
        } else {
            prompt_buf[0] = '\0';
        }

        LOG_NORMAL("Loading morph anchor latents...");
        if (output_level >= OUTPUT_NORMAL) fflush(stderr);
        timer_begin();

        anchor_center = flux_load_latent(anchor_center_latent_path, &anchor_h, &anchor_w);
        if (!anchor_center) {
            fprintf(stderr, "\nError: Failed to load center anchor latent: %s\n", flux_get_error());
            rc = 1;
            goto morph_cleanup;
        }

        anchor_tl = flux_load_latent(anchor_tl_latent_path, &h, &w);
        if (!anchor_tl) {
            fprintf(stderr, "\nError: Failed to load TL anchor latent: %s\n", flux_get_error());
            rc = 1;
            goto morph_cleanup;
        }
        if (h != anchor_h || w != anchor_w) {
            fprintf(stderr, "\nError: TL anchor latent size mismatch (%dx%d vs %dx%d)\n",
                    w, h, anchor_w, anchor_h);
            rc = 1;
            goto morph_cleanup;
        }

        anchor_tr = flux_load_latent(anchor_tr_latent_path, &h, &w);
        if (!anchor_tr) {
            fprintf(stderr, "\nError: Failed to load TR anchor latent: %s\n", flux_get_error());
            rc = 1;
            goto morph_cleanup;
        }
        if (h != anchor_h || w != anchor_w) {
            fprintf(stderr, "\nError: TR anchor latent size mismatch (%dx%d vs %dx%d)\n",
                    w, h, anchor_w, anchor_h);
            rc = 1;
            goto morph_cleanup;
        }

        anchor_bl = flux_load_latent(anchor_bl_latent_path, &h, &w);
        if (!anchor_bl) {
            fprintf(stderr, "\nError: Failed to load BL anchor latent: %s\n", flux_get_error());
            rc = 1;
            goto morph_cleanup;
        }
        if (h != anchor_h || w != anchor_w) {
            fprintf(stderr, "\nError: BL anchor latent size mismatch (%dx%d vs %dx%d)\n",
                    w, h, anchor_w, anchor_h);
            rc = 1;
            goto morph_cleanup;
        }

        anchor_br = flux_load_latent(anchor_br_latent_path, &h, &w);
        if (!anchor_br) {
            fprintf(stderr, "\nError: Failed to load BR anchor latent: %s\n", flux_get_error());
            rc = 1;
            goto morph_cleanup;
        }
        if (h != anchor_h || w != anchor_w) {
            fprintf(stderr, "\nError: BR anchor latent size mismatch (%dx%d vs %dx%d)\n",
                    w, h, anchor_w, anchor_h);
            rc = 1;
            goto morph_cleanup;
        }

        LOG_NORMAL(" done (%.1fs)\n", timer_end());
        LOG_NORMAL("Anchor latent size: %dx%d (%dx%d image space)\n",
                   anchor_w, anchor_h, anchor_w * 16, anchor_h * 16);

        if (!width_set) params.width = anchor_w * 16;
        if (!height_set) params.height = anchor_h * 16;

        params.width = (params.width / 16) * 16;
        params.height = (params.height / 16) * 16;

        if (preview_width <= 0) preview_width = (params.width < 512) ? params.width : 512;
        if (preview_height <= 0) preview_height = (params.height < 512) ? params.height : 512;
        if (preview_steps <= 0) preview_steps = flux_is_distilled(ctx) ? 4 : 10;
        if (preview_guidance <= 0.0f) {
            preview_guidance = flux_is_distilled(ctx) ? 1.0f : 4.0f;
        }

        preview_width = (preview_width / 16) * 16;
        preview_height = (preview_height / 16) * 16;
        if (preview_width < 64 || preview_height < 64) {
            fprintf(stderr, "Error: Preview size must be at least 64x64\n");
            rc = 1;
            goto morph_cleanup;
        }
        if (preview_steps < 1 || preview_steps > FLUX_MAX_STEPS) {
            fprintf(stderr, "Error: Preview steps must be between 1 and %d\n", FLUX_MAX_STEPS);
            rc = 1;
            goto morph_cleanup;
        }

        preview_params.width = preview_width;
        preview_params.height = preview_height;
        preview_params.num_steps = preview_steps;
        preview_params.guidance = preview_guidance;

        latent_count = (size_t)FLUX_LATENT_CHANNELS * (size_t)anchor_h * (size_t)anchor_w;
        mixed_latent = (float *)malloc(latent_count * sizeof(float));
        if (!mixed_latent) {
            fprintf(stderr, "Error: Out of memory allocating mixed latent buffer\n");
            rc = 1;
            goto morph_cleanup;
        }

        LOG_NORMAL("Morph daemon ready.\n");
        LOG_NORMAL("Commands:\n");
        LOG_NORMAL("  preview <x> <y> <seed> <output_png>\n");
        LOG_NORMAL("  render  <x> <y> <seed> <output_png>\n");
        LOG_NORMAL("  weights <x> <y>\n");
        LOG_NORMAL("  prompt <text>\n");
        LOG_NORMAL("  quit\n");
        printf("{\"ok\":true,\"event\":\"ready\",\"latent_h\":%d,\"latent_w\":%d,\"render_w\":%d,\"render_h\":%d,\"preview_w\":%d,\"preview_h\":%d}\n",
               anchor_h, anchor_w, params.width, params.height, preview_params.width, preview_params.height);
        fflush(stdout);

        char line[4096];
        while (fgets(line, sizeof(line), stdin) != NULL) {
            char *cmd = trim_whitespace(line);
            if (*cmd == '\0') continue;

            if (strcmp(cmd, "quit") == 0) {
                printf("{\"ok\":true,\"event\":\"bye\"}\n");
                fflush(stdout);
                break;
            }

            if (strcmp(cmd, "help") == 0) {
                printf("{\"ok\":true,\"event\":\"help\",\"commands\":\"preview x y seed out | render x y seed out | weights x y | prompt TEXT | quit\"}\n");
                fflush(stdout);
                continue;
            }

            if (strncmp(cmd, "prompt ", 7) == 0) {
                char *new_prompt = trim_whitespace(cmd + 7);
                strncpy(prompt_buf, new_prompt, sizeof(prompt_buf) - 1);
                prompt_buf[sizeof(prompt_buf) - 1] = '\0';
                printf("{\"ok\":true,\"event\":\"prompt\",\"prompt_len\":%zu}\n", strlen(prompt_buf));
                fflush(stdout);
                continue;
            }

            if (strncmp(cmd, "weights ", 8) == 0) {
                float x = 0.0f, y = 0.0f;
                if (sscanf(cmd + 8, "%f %f", &x, &y) != 2) {
                    printf("{\"ok\":false,\"error\":\"Usage: weights <x> <y>\"}\n");
                    fflush(stdout);
                    continue;
                }
                flux_morph_weights weights;
                if (flux_compute_style_morph_weights(x, y, morph_beta, &weights) != 0) {
                    printf("{\"ok\":false,\"error\":\"%s\"}\n", flux_get_error());
                    fflush(stdout);
                    continue;
                }
                printf("{\"ok\":true,\"event\":\"weights\",\"center\":%.6f,\"tl\":%.6f,\"tr\":%.6f,\"bl\":%.6f,\"br\":%.6f}\n",
                       weights.center, weights.tl, weights.tr, weights.bl, weights.br);
                fflush(stdout);
                continue;
            }

            int is_preview = 0;
            char *args = NULL;
            if (strncmp(cmd, "preview ", 8) == 0) {
                is_preview = 1;
                args = cmd + 8;
            } else if (strncmp(cmd, "render ", 7) == 0) {
                is_preview = 0;
                args = cmd + 7;
            } else {
                printf("{\"ok\":false,\"error\":\"Unknown command\"}\n");
                fflush(stdout);
                continue;
            }

            float x = 0.0f, y = 0.0f;
            long long seed = 0;
            char output_file[2048];
            if (sscanf(args, "%f %f %lld %2047s", &x, &y, &seed, output_file) != 4) {
                printf("{\"ok\":false,\"error\":\"Usage: preview/render <x> <y> <seed> <output_png>\"}\n");
                fflush(stdout);
                continue;
            }

            flux_morph_weights weights;
            if (flux_compute_style_morph_weights(x, y, morph_beta, &weights) != 0) {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", flux_get_error());
                fflush(stdout);
                continue;
            }

            if (flux_mix_style_latents(anchor_center, anchor_tl, anchor_tr, anchor_bl, anchor_br,
                                       anchor_h, anchor_w, &weights, mixed_latent) != 0) {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", flux_get_error());
                fflush(stdout);
                continue;
            }

            flux_params req = is_preview ? preview_params : params;
            req.seed = (int64_t)seed;
            flux_image *img = flux_img2img_latent(ctx, prompt_buf, mixed_latent,
                                                  anchor_h, anchor_w, &req);
            if (!img) {
                printf("{\"ok\":false,\"error\":\"%s\"}\n", flux_get_error());
                fflush(stdout);
                continue;
            }

            if (flux_image_save_with_seed(img, output_file, (int64_t)seed) != 0) {
                flux_image_free(img);
                printf("{\"ok\":false,\"error\":\"Failed to save output image\"}\n");
                fflush(stdout);
                continue;
            }
            flux_image_free(img);

            printf("{\"ok\":true,\"mode\":\"%s\",\"output\":\"%s\",\"seed\":%lld,\"center\":%.6f,\"tl\":%.6f,\"tr\":%.6f,\"bl\":%.6f,\"br\":%.6f}\n",
                   is_preview ? "preview" : "render",
                   output_file,
                   seed,
                   weights.center, weights.tl, weights.tr, weights.bl, weights.br);
            fflush(stdout);
        }

morph_cleanup:
        free(mixed_latent);
        free(anchor_center);
        free(anchor_tl);
        free(anchor_tr);
        free(anchor_bl);
        free(anchor_br);
        flux_free(ctx);
#ifdef USE_METAL
        flux_metal_cleanup();
#endif
        return rc;
    }

    if (grid_mode) {
        int rc = 0;
        float *latents[4] = {NULL, NULL, NULL, NULL};
        int lh[4] = {0}, lw[4] = {0};
        float *interp = NULL, *temp1 = NULL, *temp2 = NULL;
        flux_image *sheet = NULL;
        int num_corners = (num_inputs == 4) ? 4 : 3;

        /* Load or encode all corner inputs */
        for (int idx = 0; idx < num_corners; idx++) {
            const char *path = input_paths[idx];
            size_t plen = strlen(path);
            int is_latent = (plen >= 7 &&
                             strcmp(path + plen - 7, ".flxlat") == 0);

            if (is_latent) {
                LOG_NORMAL("Loading latent %s...", path);
                if (output_level >= OUTPUT_NORMAL) fflush(stderr);
                timer_begin();
                latents[idx] = flux_load_latent(path, &lh[idx], &lw[idx]);
                if (!latents[idx]) {
                    fprintf(stderr, "\nError: Failed to load latent: %s\n",
                            flux_get_error());
                    rc = 1;
                    goto grid_cleanup;
                }
                LOG_NORMAL(" done (%.1fs)\n", timer_end());
            } else {
                LOG_NORMAL("Encoding %s...", path);
                if (output_level >= OUTPUT_NORMAL) fflush(stderr);
                timer_begin();
                flux_image *img = flux_image_load(path);
                if (!img) {
                    fprintf(stderr, "\nError: Failed to load image: %s\n",
                            path);
                    rc = 1;
                    goto grid_cleanup;
                }

                flux_image *to_encode = img;
                flux_image *resized = NULL;
                if (width_set && height_set) {
                    int enc_w = (params.width / 16) * 16;
                    int enc_h = (params.height / 16) * 16;
                    if (img->width != enc_w || img->height != enc_h) {
                        resized = flux_image_resize(img, enc_w, enc_h);
                        if (!resized) {
                            fprintf(stderr, "\nError: Failed to resize\n");
                            flux_image_free(img);
                            rc = 1;
                            goto grid_cleanup;
                        }
                        to_encode = resized;
                    }
                }

                latents[idx] = flux_encode_image(ctx, to_encode,
                                                  &lh[idx], &lw[idx]);
                if (resized) flux_image_free(resized);
                flux_image_free(img);
                if (!latents[idx]) {
                    fprintf(stderr, "\nError: Failed to encode: %s\n",
                            flux_get_error());
                    rc = 1;
                    goto grid_cleanup;
                }
                LOG_NORMAL(" done (%.1fs) [%dx%d latent]\n",
                           timer_end(), lw[idx], lh[idx]);
            }
        }

        /* Validate all latents have same dimensions */
        for (int idx = 1; idx < num_corners; idx++) {
            if (lh[idx] != lh[0] || lw[idx] != lw[0]) {
                fprintf(stderr, "Error: Latent size mismatch: input %d is "
                        "%dx%d but input 1 is %dx%d\n"
                        "  Encode all images at the same -W/-H.\n",
                        idx + 1, lw[idx], lh[idx], lw[0], lh[0]);
                rc = 1;
                goto grid_cleanup;
            }
        }

        int lat_h = lh[0], lat_w = lw[0];
        size_t latent_count = (size_t)FLUX_LATENT_CHANNELS *
                              (size_t)lat_h * (size_t)lat_w;

        /* Synthesize 4th corner if only 3 inputs (parallelogram completion):
         * D = B + C - A  (top-right + bottom-left - top-left) */
        if (num_corners == 3) {
            latents[3] = (float *)malloc(latent_count * sizeof(float));
            if (!latents[3]) {
                fprintf(stderr, "Error: Out of memory\n");
                rc = 1;
                goto grid_cleanup;
            }
            for (size_t i = 0; i < latent_count; i++) {
                latents[3][i] = latents[1][i] + latents[2][i] - latents[0][i];
            }
            LOG_NORMAL("Synthesized 4th corner (parallelogram completion)\n");
        }

        /* Allocate work buffers */
        interp = (float *)malloc(latent_count * sizeof(float));
        temp1 = (float *)malloc(latent_count * sizeof(float));
        temp2 = (float *)malloc(latent_count * sizeof(float));
        if (!interp || !temp1 || !temp2) {
            fprintf(stderr, "Error: Out of memory\n");
            rc = 1;
            goto grid_cleanup;
        }

        int cell_w = lat_w * 16;
        int cell_h = lat_h * 16;
        int sheet_w = cell_w * latent_grid_w;
        int sheet_h = cell_h * latent_grid_h;

        sheet = flux_image_create(sheet_w, sheet_h, 3);
        if (!sheet) {
            fprintf(stderr, "Error: Failed to create %dx%d sprite sheet\n",
                    sheet_w, sheet_h);
            rc = 1;
            goto grid_cleanup;
        }

        LOG_NORMAL("Generating %dx%d grid (%dx%d sprite sheet, "
                   "%dx%d cells)...\n",
                   latent_grid_w, latent_grid_h, sheet_w, sheet_h,
                   cell_w, cell_h);

        int total = latent_grid_w * latent_grid_h;
        int frame = 0;

        for (int gy = 0; gy < latent_grid_h; gy++) {
            float v = (latent_grid_h > 1)
                      ? (float)gy / (float)(latent_grid_h - 1) : 0.0f;
            for (int gx = 0; gx < latent_grid_w; gx++) {
                float u = (latent_grid_w > 1)
                          ? (float)gx / (float)(latent_grid_w - 1) : 0.0f;
                frame++;

                /* Bilinear slerp:
                 * top    = slerp(A, B, u)
                 * bottom = slerp(C, D, u)
                 * result = slerp(top, bottom, v) */
                flux_slerp_latents(latents[0], latents[1],
                                   lat_h, lat_w, u, temp1);
                flux_slerp_latents(latents[2], latents[3],
                                   lat_h, lat_w, u, temp2);
                flux_slerp_latents(temp1, temp2,
                                   lat_h, lat_w, v, interp);

                LOG_NORMAL("  Cell [%d,%d] (%d/%d, u=%.2f v=%.2f)...",
                           gx, gy, frame, total, u, v);
                if (output_level >= OUTPUT_NORMAL) fflush(stderr);
                timer_begin();

                flux_image *cell = flux_decode_latent(ctx, interp,
                                                      lat_h, lat_w);
                if (!cell) {
                    fprintf(stderr, "\nError: Failed to decode cell [%d,%d]: "
                            "%s\n", gx, gy, flux_get_error());
                    rc = 1;
                    goto grid_cleanup;
                }

                /* Blit cell into sprite sheet */
                int ox = gx * cell_w;
                int oy = gy * cell_h;
                for (int y = 0; y < cell->height; y++) {
                    memcpy(sheet->data + ((oy + y) * sheet_w + ox) * 3,
                           cell->data + y * cell->width * cell->channels,
                           cell_w * 3);
                }
                flux_image_free(cell);

                LOG_NORMAL(" done (%.1fs)\n", timer_end());
            }
        }

        if (flux_image_save(sheet, output_path) != 0) {
            fprintf(stderr, "Error: Failed to save %s\n", output_path);
            rc = 1;
            goto grid_cleanup;
        }

        LOG_NORMAL("Latent grid complete: %dx%d sprite sheet saved to %s\n",
                   latent_grid_w, latent_grid_h, output_path);

grid_cleanup:
        for (int idx = 0; idx < 4; idx++) free(latents[idx]);
        free(interp);
        free(temp1);
        free(temp2);
        flux_image_free(sheet);
        flux_free(ctx);
#ifdef USE_METAL
        flux_metal_cleanup();
#endif
        return rc;
    }

    if (walk_mode) {
        int rc = 0;
        float *latent_a = NULL;
        float *latent_b = NULL;
        float *interp = NULL;
        int la_h = 0, la_w = 0, lb_h = 0, lb_w = 0;

        /* Load or encode the two inputs */
        for (int idx = 0; idx < 2; idx++) {
            const char *path = input_paths[idx];
            size_t plen = strlen(path);
            int is_latent = (plen >= 7 &&
                             strcmp(path + plen - 7, ".flxlat") == 0);
            int *lh = (idx == 0) ? &la_h : &lb_h;
            int *lw = (idx == 0) ? &la_w : &lb_w;
            float **dst = (idx == 0) ? &latent_a : &latent_b;

            if (is_latent) {
                LOG_NORMAL("Loading latent %s...", path);
                if (output_level >= OUTPUT_NORMAL) fflush(stderr);
                timer_begin();
                *dst = flux_load_latent(path, lh, lw);
                if (!*dst) {
                    fprintf(stderr, "\nError: Failed to load latent: %s\n",
                            flux_get_error());
                    rc = 1;
                    goto walk_cleanup;
                }
                LOG_NORMAL(" done (%.1fs)\n", timer_end());
            } else {
                LOG_NORMAL("Encoding %s...", path);
                if (output_level >= OUTPUT_NORMAL) fflush(stderr);
                timer_begin();
                flux_image *img = flux_image_load(path);
                if (!img) {
                    fprintf(stderr, "\nError: Failed to load image: %s\n", path);
                    rc = 1;
                    goto walk_cleanup;
                }

                /* Resize if dimensions were explicitly set */
                flux_image *to_encode = img;
                flux_image *resized = NULL;
                if (width_set && height_set) {
                    int enc_w = (params.width / 16) * 16;
                    int enc_h = (params.height / 16) * 16;
                    if (img->width != enc_w || img->height != enc_h) {
                        resized = flux_image_resize(img, enc_w, enc_h);
                        if (!resized) {
                            fprintf(stderr, "\nError: Failed to resize image\n");
                            flux_image_free(img);
                            rc = 1;
                            goto walk_cleanup;
                        }
                        to_encode = resized;
                    }
                }

                *dst = flux_encode_image(ctx, to_encode, lh, lw);
                if (resized) flux_image_free(resized);
                flux_image_free(img);
                if (!*dst) {
                    fprintf(stderr, "\nError: Failed to encode image: %s\n",
                            flux_get_error());
                    rc = 1;
                    goto walk_cleanup;
                }
                LOG_NORMAL(" done (%.1fs) [%dx%d latent]\n",
                           timer_end(), *lw, *lh);
            }
        }

        /* Validate matching dimensions */
        if (la_h != lb_h || la_w != lb_w) {
            fprintf(stderr, "Error: Latent size mismatch: %dx%d vs %dx%d\n"
                    "  Encode both images at the same -W/-H to match.\n",
                    la_w, la_h, lb_w, lb_h);
            rc = 1;
            goto walk_cleanup;
        }

        size_t latent_count = (size_t)FLUX_LATENT_CHANNELS *
                              (size_t)la_h * (size_t)la_w;
        interp = (float *)malloc(latent_count * sizeof(float));
        if (!interp) {
            fprintf(stderr, "Error: Out of memory\n");
            rc = 1;
            goto walk_cleanup;
        }

        LOG_NORMAL("Generating %d frames (%dx%d)...\n",
                   latent_walk_frames, la_w * 16, la_h * 16);

        char frame_path[2048];
        for (int f = 0; f < latent_walk_frames; f++) {
            float t = (latent_walk_frames > 1)
                      ? (float)f / (float)(latent_walk_frames - 1)
                      : 0.0f;

            flux_slerp_latents(latent_a, latent_b, la_h, la_w, t, interp);

            LOG_NORMAL("  Frame %d/%d (t=%.3f)...", f + 1, latent_walk_frames, t);
            if (output_level >= OUTPUT_NORMAL) fflush(stderr);
            timer_begin();

            flux_image *img = flux_decode_latent(ctx, interp, la_h, la_w);
            if (!img) {
                fprintf(stderr, "\nError: Failed to decode frame %d: %s\n",
                        f, flux_get_error());
                rc = 1;
                goto walk_cleanup;
            }

            /* Build output path */
            if (strchr(output_path, '%')) {
                snprintf(frame_path, sizeof(frame_path), output_path, f);
            } else {
                /* Insert frame number before extension */
                const char *dot = strrchr(output_path, '.');
                if (dot) {
                    int prefix_len = (int)(dot - output_path);
                    snprintf(frame_path, sizeof(frame_path),
                             "%.*s_%03d%s", prefix_len, output_path,
                             f, dot);
                } else {
                    snprintf(frame_path, sizeof(frame_path),
                             "%s_%03d", output_path, f);
                }
            }

            if (flux_image_save(img, frame_path) != 0) {
                fprintf(stderr, "\nError: Failed to save %s\n", frame_path);
                flux_image_free(img);
                rc = 1;
                goto walk_cleanup;
            }
            flux_image_free(img);

            LOG_NORMAL(" %s (%.1fs)\n", frame_path, timer_end());
        }

        LOG_NORMAL("Latent walk complete: %d frames written.\n",
                   latent_walk_frames);

walk_cleanup:
        free(latent_a);
        free(latent_b);
        free(interp);
        flux_free(ctx);
#ifdef USE_METAL
        flux_metal_cleanup();
#endif
        return rc;
    }

    /* Set up progress callbacks (for normal and verbose modes) */
    if (output_level >= OUTPUT_NORMAL) {
        cli_setup_progress();
    }

    /* Set up step image callback if requested */
    if (show_steps) {
        if (graphics_proto == TERM_PROTO_NONE) {
            fprintf(stderr, "Warning: --show-steps requires a supported terminal (Kitty, Ghostty, iTerm2, WezTerm, or Konsole)\n");
        } else {
            cli_graphics_proto = graphics_proto;
            flux_set_step_image_callback(ctx, cli_step_image_callback);
        }
    }

    /* Generate image */
    flux_image *output = NULL;
    struct timeval total_start_tv;
    gettimeofday(&total_start_tv, NULL);

    if (debug_py) {
        /* ============== Debug mode: use Python inputs ============== */
        LOG_NORMAL("Debug mode: loading Python inputs from /tmp/py_*.bin\n");
        output = flux_img2img_debug_py(ctx, &params);
    } else if (input_latent_path) {
        /* ============== img2img from pre-encoded latent ============== */
        LOG_NORMAL("Loading input latent...");
        if (output_level >= OUTPUT_NORMAL) fflush(stderr);
        timer_begin();

        int latent_h = 0, latent_w = 0;
        float *input_latent = flux_load_latent(input_latent_path, &latent_h, &latent_w);
        if (!input_latent) {
            fprintf(stderr, "\nError: Failed to load latent: %s\n", flux_get_error());
            flux_free(ctx);
            return 1;
        }

        LOG_NORMAL(" done (%.1fs)\n", timer_end());
        LOG_VERBOSE("  Input latent: %dx%d (image space %dx%d)\n",
                    latent_w, latent_h, latent_w * 16, latent_h * 16);

        if (!width_set) params.width = latent_w * 16;
        if (!height_set) params.height = latent_h * 16;

        output = flux_img2img_latent(ctx, prompt, input_latent, latent_h, latent_w, &params);
        free(input_latent);
    } else if (num_inputs > 0) {
        /* ============== Image-to-image mode (single or multi-reference) ============== */
        LOG_NORMAL("Loading %d input image%s...", num_inputs, num_inputs > 1 ? "s" : "");
        if (output_level >= OUTPUT_NORMAL) fflush(stderr);
        timer_begin();

        flux_image *inputs[MAX_INPUT_IMAGES];
        for (int i = 0; i < num_inputs; i++) {
            inputs[i] = flux_image_load(input_paths[i]);
            if (!inputs[i]) {
                fprintf(stderr, "\nError: Failed to load input image: %s\n", input_paths[i]);
                for (int j = 0; j < i; j++) flux_image_free(inputs[j]);
                flux_free(ctx);
                return 1;
            }
        }

        LOG_NORMAL(" done (%.1fs)\n", timer_end());
        for (int i = 0; i < num_inputs; i++) {
            LOG_VERBOSE("  Input[%d]: %dx%d, %d channels\n",
                        i + 1, inputs[i]->width, inputs[i]->height, inputs[i]->channels);
        }

        /* Use first input image dimensions if not explicitly set */
        if (!width_set) params.width = inputs[0]->width;
        if (!height_set) params.height = inputs[0]->height;

        /* Generate with multi-reference */
        output = flux_multiref(ctx, prompt, (const flux_image **)inputs, num_inputs, &params);

        for (int i = 0; i < num_inputs; i++) {
            flux_image_free(inputs[i]);
        }

    } else if (embeddings_path) {
        /* ============== External embeddings mode ============== */
        LOG_NORMAL("Loading embeddings...");
        if (output_level >= OUTPUT_NORMAL) fflush(stderr);
        timer_begin();

        FILE *emb_file = fopen(embeddings_path, "rb");
        if (!emb_file) {
            fprintf(stderr, "\nError: Failed to open embeddings file: %s\n", embeddings_path);
            flux_free(ctx);
            return 1;
        }

        fseek(emb_file, 0, SEEK_END);
        long file_size = ftell(emb_file);
        fseek(emb_file, 0, SEEK_SET);

        int text_dim = flux_text_dim(ctx);
        int text_seq = file_size / (text_dim * sizeof(float));

        float *text_emb = (float *)malloc(file_size);
        if (fread(text_emb, 1, file_size, emb_file) != (size_t)file_size) {
            fprintf(stderr, "\nError: Failed to read embeddings file\n");
            free(text_emb);
            fclose(emb_file);
            flux_free(ctx);
            return 1;
        }
        fclose(emb_file);

        LOG_NORMAL(" done (%.1fs)\n", timer_end());
        LOG_VERBOSE("  Embeddings: %d tokens x %d dims (%.2f MB)\n",
                    text_seq, text_dim, file_size / (1024.0 * 1024.0));

        /* Load noise if provided */
        float *noise = NULL;
        int noise_size = 0;
        if (noise_path) {
            LOG_VERBOSE("Loading noise from %s...\n", noise_path);

            FILE *noise_file = fopen(noise_path, "rb");
            if (!noise_file) {
                fprintf(stderr, "Error: Failed to open noise file: %s\n", noise_path);
                free(text_emb);
                flux_free(ctx);
                return 1;
            }

            fseek(noise_file, 0, SEEK_END);
            long noise_file_size = ftell(noise_file);
            fseek(noise_file, 0, SEEK_SET);

            noise_size = noise_file_size / sizeof(float);
            noise = (float *)malloc(noise_file_size);
            if (fread(noise, 1, noise_file_size, noise_file) != (size_t)noise_file_size) {
                fprintf(stderr, "Error: Failed to read noise file\n");
                free(noise);
                free(text_emb);
                fclose(noise_file);
                flux_free(ctx);
                return 1;
            }
            fclose(noise_file);
            LOG_VERBOSE("  Noise: %d floats\n", noise_size);
        }

        /* Generate */
        if (noise) {
            output = flux_generate_with_embeddings_and_noise(ctx, text_emb, text_seq,
                                                              noise, noise_size, &params);
            free(noise);
        } else {
            output = flux_generate_with_embeddings(ctx, text_emb, text_seq, &params);
        }
        free(text_emb);

    } else {
        /* ============== Text-to-image mode ============== */
        /* Note: flux_generate handles text encoding internally.
         * We can't easily time it separately without modifying the library.
         * The progress callbacks will show denoising progress. */
        output = flux_generate(ctx, prompt, &params);
    }

    /* Finish progress display */
    cli_finish_progress();

    /* Clear step image callback if it was set */
    if (show_steps) {
        flux_set_step_image_callback(ctx, NULL);
    }

    if (!output) {
        fprintf(stderr, "Error: Generation failed: %s\n", flux_get_error());
        flux_free(ctx);
        return 1;
    }

    struct timeval total_end_tv;
    gettimeofday(&total_end_tv, NULL);
    double total_time = (total_end_tv.tv_sec - total_start_tv.tv_sec) +
                        (total_end_tv.tv_usec - total_start_tv.tv_usec) / 1000000.0;
    LOG_VERBOSE("Generated in %.1fs total\n", total_time);
    LOG_VERBOSE("  Output: %dx%d, %d channels\n",
                output->width, output->height, output->channels);

    /* Save output */
    LOG_NORMAL("Saving...");
    if (output_level >= OUTPUT_NORMAL) fflush(stderr);
    timer_begin();

    if (flux_image_save_with_seed(output, output_path, actual_seed) != 0) {
        fprintf(stderr, "\nError: Failed to save image: %s\n", output_path);
        flux_image_free(output);
        flux_free(ctx);
        return 1;
    }

    LOG_NORMAL(" %s %dx%d (%.1fs)\n", output_path, output->width, output->height, timer_end());

    /* Display image in terminal if requested */
    if (show_image) {
        terminal_display_png(output_path, graphics_proto);
    }

    /* Print total time (always, unless quiet) */
    struct timeval final_tv;
    gettimeofday(&final_tv, NULL);
    double total_time_final = (final_tv.tv_sec - total_start_tv.tv_sec) +
                              (final_tv.tv_usec - total_start_tv.tv_usec) / 1000000.0;
    LOG_NORMAL("Total generation time: %.1f seconds\n", load_time + total_time_final);

    /* Cleanup */
    flux_image_free(output);
    flux_free(ctx);

#ifdef USE_METAL
    flux_metal_cleanup();
#endif

    return 0;
}
