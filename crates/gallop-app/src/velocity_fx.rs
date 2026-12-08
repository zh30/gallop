//! GPU-accelerated "Slipstream Velocity Field" motion engine for Gallop's
//! Hero Throughput card during `EngineState::Generating`.
//!
//! Renders six cohesive right-to-left kinetic layers directly on Metal via GPUI:
//! 1. Ambient right-edge intake wash + optical intake bloom
//! 2. 9 broad & razor anamorphic lens-flare ribbons (analytic Gaussian bloom +
//!    tapered light wave + white-cyan specular core + 4-point star-glints)
//! 3. 48 three-plane parallax speed-line streaks (Far / Mid / Near photon bolts)
//!    paired with 12 glowing token-spark particles with feathered vapor trails
//! 4. Left-side dark glass readability cushion behind the 46px throughput digits
//! 5. Synchronized top & bottom glass border-beam sweeps (clamped inside 15px corners)
//! 6. Velocity-coupled smooth ramp-in / coast-down physics (0% GPU/CPU when idle,
//!    with native macOS Reduce Motion fallback).

use gpui::{
    fill, hsla, linear_color_stop, linear_gradient, point, px, size, Bounds, BoxShadow,
    ContentMask, Corners, Hsla, PathBuilder, Pixels, Window,
};
use std::time::Instant;

/// Live kinetic parameters fed into the Hero card renderer each frame.
#[derive(Clone, Copy, Debug)]
pub struct VelocityRenderParams {
    /// Smoothly ramped energy in `[0.0, 1.0]` (0 = idle, 1 = full generating warp).
    pub energy: f32,
    /// Monotonically integrated flight phase (never jumps backward when tok/s changes).
    pub phase: f32,
    /// Wall-clock seconds for shimmer, border beams, and emitter beacon breathing.
    pub pulse_t: f32,
    /// Current velocity multiplier (`~0.85..2.40`), scaling streak speed & elongation.
    pub speed_mult: f32,
    /// Extra optical boost in `[0.0, 1.0]` during ultra-fast Prefill (`> 400 tok/s`).
    pub prefill_warp: f32,
    /// Honors macOS "Reduce Motion" accessibility preference.
    pub reduce_motion: bool,
}

impl VelocityRenderParams {
    pub fn is_visible(&self) -> bool {
        self.energy > 0.004
    }
}

/// Persistent animation state owned by `GallopControlCenter`.
pub struct VelocityFxState {
    energy: f32,
    phase: f32,
    pulse_t: f32,
    speed_mult: f32,
    prefill_warp: f32,
    last_tick: Instant,
    reduce_motion: bool,
    last_a11y_check: Instant,
}

impl VelocityFxState {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            energy: 0.0,
            phase: 0.0,
            pulse_t: 0.0,
            speed_mult: 1.0,
            prefill_warp: 0.0,
            last_tick: now,
            reduce_motion: query_macos_reduce_motion(),
            last_a11y_check: now,
        }
    }

    /// Advance physics by one display frame and return `(render_params, needs_next_frame)`.
    ///
    /// When `needs_next_frame` is `false`, callers skip `window.request_animation_frame()`
    /// so the idle app consumes 0% GPU/CPU.
    pub fn tick(
        &mut self,
        is_generating: bool,
        is_prefilling: bool,
        decode_tok_s: f32,
        prefill_tok_s: f32,
    ) -> (VelocityRenderParams, bool) {
        let now = Instant::now();
        let dt = now
            .saturating_duration_since(self.last_tick)
            .as_secs_f32()
            .clamp(0.001, 0.05);
        self.last_tick = now;

        // Re-check macOS Reduce Motion setting every 3 seconds (cheap ObjC call).
        if now
            .saturating_duration_since(self.last_a11y_check)
            .as_secs_f32()
            > 3.0
        {
            self.reduce_motion = query_macos_reduce_motion();
            self.last_a11y_check = now;
        }

        self.step_with_dt(dt, is_generating, is_prefilling, decode_tok_s, prefill_tok_s)
    }

    /// Deterministic physics step for both runtime ticks and unit tests.
    fn step_with_dt(
        &mut self,
        dt: f32,
        is_generating: bool,
        is_prefilling: bool,
        decode_tok_s: f32,
        prefill_tok_s: f32,
    ) -> (VelocityRenderParams, bool) {
        // Critically damped asymmetric envelope:
        // - Snappy ~180ms ignition when generation starts
        // - Smooth ~450ms coast-down when generation finishes so streaks exit cleanly left
        let target_energy = if is_generating { 1.0 } else { 0.0 };
        let rate = if is_generating { 9.0 } else { 3.6 };
        let alpha = 1.0 - (-dt * rate).exp();
        self.energy += (target_energy - self.energy) * alpha;
        if !is_generating && self.energy < 0.003 {
            self.energy = 0.0;
        }

        // Smooth transition into high-energy Prefill Warp mode
        let target_prefill = if is_generating && is_prefilling {
            1.0
        } else {
            0.0
        };
        self.prefill_warp += (target_prefill - self.prefill_warp) * (1.0 - (-dt * 7.0).exp());

        let target_speed = if is_generating {
            if is_prefilling {
                // 500..1200+ tok/s prefill -> thrilling hyper-warp speed
                let pf_norm = ((prefill_tok_s.max(400.0) - 300.0) / 900.0).clamp(0.0, 1.0);
                1.80 + 0.60 * pf_norm
            } else {
                // 25..120 tok/s decode -> brisk slipstream flow
                let dec_norm = (decode_tok_s.max(30.0) / 85.0).clamp(0.30, 1.40);
                1.00 + 0.72 * dec_norm
            }
        } else {
            // Gently decelerate while coasting off-screen
            0.78
        };
        self.speed_mult += (target_speed - self.speed_mult) * (1.0 - (-dt * 5.0).exp());

        // Integrate phase monotonically so speed changes never jerk particles backward.
        if self.energy > 0.003 {
            self.phase += dt * self.speed_mult;
            self.pulse_t += dt;
        }

        let params = VelocityRenderParams {
            energy: self.energy,
            phase: self.phase,
            pulse_t: self.pulse_t,
            speed_mult: self.speed_mult,
            prefill_warp: self.prefill_warp,
            reduce_motion: self.reduce_motion,
        };
        let needs_next_frame = is_generating || self.energy > 0.004;
        (params, needs_next_frame)
    }
}

/// Query macOS System Settings -> Accessibility -> Display -> Reduce Motion.
#[cfg(target_os = "macos")]
fn query_macos_reduce_motion() -> bool {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    unsafe {
        let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
        if workspace.is_null() {
            return false;
        }
        let reduced: bool = msg_send![workspace, accessibilityDisplayShouldReduceMotion];
        reduced
    }
}

#[cfg(not(target_os = "macos"))]
fn query_macos_reduce_motion() -> bool {
    false
}

// =============================================================================
// Deterministic Procedural Particle & Flare Descriptors (Zero Per-Frame Allocs)
// =============================================================================

#[derive(Clone, Copy)]
struct FlareSpec {
    y_norm: f32,
    speed: f32,      // screens per phase-second
    phase_off: f32,  // initial wrap offset [0, 1)
    width: f32,      // base ribbon length in px
    height: f32,     // ribbon height in px
    blur: f32,       // optical halo blur radius in px
    hue: f32,        // HSLA hue (emerald 0.45 .. cyan 0.54 .. sky/prism 0.62)
    sat: f32,
    light: f32,
    alpha: f32,
    has_glint: bool, // whether a 4-point optical star-glint rides the leading head
}

#[derive(Clone, Copy)]
struct ParticleSpec {
    y_norm: f32,
    speed: f32,
    phase_off: f32,
    base_len: f32,
    thickness: f32,
    hue: f32,
    sat: f32,
    light: f32,
    alpha: f32,
    /// 0 = Far depth hairline, 1 = Mid comet, 2 = Near blazing photon bolt
    plane: u8,
}

#[derive(Clone, Copy)]
struct SparkSpec {
    y_norm: f32,
    speed: f32,
    phase_off: f32,
    radius: f32,
    tail_len: f32,
    hue: f32,
    alpha: f32,
}

/// 9 staggered anamorphic optical light-flare sweeps racing Right -> Left:
/// 3 wide atmospheric light waves + 6 crisp high-velocity anamorphic glare streaks.
const FLARES: [FlareSpec; 9] = [
    // --- 3 Wide Atmospheric Light Waves ---
    FlareSpec {
        y_norm: 0.22,
        speed: 0.86,
        phase_off: 0.06,
        width: 320.0,
        height: 30.0,
        blur: 28.0,
        hue: 0.535, // Electric Cyan (#64D2FF)
        sat: 0.96,
        light: 0.68,
        alpha: 0.28,
        has_glint: true,
    },
    FlareSpec {
        y_norm: 0.56,
        speed: 0.74,
        phase_off: 0.52,
        width: 340.0,
        height: 36.0,
        blur: 32.0,
        hue: 0.465, // Emerald Mint (#34D399)
        sat: 0.88,
        light: 0.64,
        alpha: 0.24,
        has_glint: false,
    },
    FlareSpec {
        y_norm: 0.82,
        speed: 0.98,
        phase_off: 0.81,
        width: 295.0,
        height: 26.0,
        blur: 26.0,
        hue: 0.585, // Cobalt Sky (#60A5FA)
        sat: 0.94,
        light: 0.68,
        alpha: 0.26,
        has_glint: true,
    },
    // --- 6 High-Energy Crisp Anamorphic Glare Streaks ---
    FlareSpec {
        y_norm: 0.12,
        speed: 1.54,
        phase_off: 0.24,
        width: 245.0,
        height: 10.0,
        blur: 14.0,
        hue: 0.545, // Glacier White-Cyan
        sat: 0.96,
        light: 0.78,
        alpha: 0.40,
        has_glint: true,
    },
    FlareSpec {
        y_norm: 0.34,
        speed: 1.32,
        phase_off: 0.68,
        width: 270.0,
        height: 13.0,
        blur: 18.0,
        hue: 0.520, // Bright Aqua-Cyan
        sat: 0.95,
        light: 0.74,
        alpha: 0.36,
        has_glint: true,
    },
    FlareSpec {
        y_norm: 0.46,
        speed: 1.72,
        phase_off: 0.14,
        width: 215.0,
        height: 8.0,
        blur: 13.0,
        hue: 0.620, // Subtle Prism Ice-Indigo accent
        sat: 0.90,
        light: 0.74,
        alpha: 0.34,
        has_glint: true,
    },
    FlareSpec {
        y_norm: 0.66,
        speed: 1.44,
        phase_off: 0.39,
        width: 260.0,
        height: 12.0,
        blur: 17.0,
        hue: 0.480, // Vibrant Teal-Mint
        sat: 0.92,
        light: 0.72,
        alpha: 0.36,
        has_glint: true,
    },
    FlareSpec {
        y_norm: 0.75,
        speed: 1.84,
        phase_off: 0.91,
        width: 205.0,
        height: 7.5,
        blur: 12.0,
        hue: 0.540, // Razor Electric Cyan
        sat: 0.98,
        light: 0.80,
        alpha: 0.42,
        has_glint: true,
    },
    FlareSpec {
        y_norm: 0.90,
        speed: 1.24,
        phase_off: 0.47,
        width: 235.0,
        height: 10.5,
        blur: 15.0,
        hue: 0.605, // Cool Prism Blue
        sat: 0.92,
        light: 0.72,
        alpha: 0.34,
        has_glint: false,
    },
];

/// Generate 48 deterministic quasi-random speed-line particles across 3 parallax planes.
const fn build_particles() -> [ParticleSpec; 48] {
    let mut arr = [ParticleSpec {
        y_norm: 0.5,
        speed: 1.0,
        phase_off: 0.0,
        base_len: 40.0,
        thickness: 1.5,
        hue: 0.54,
        sat: 0.9,
        light: 0.7,
        alpha: 0.4,
        plane: 0,
    }; 48];

    let mut i = 0usize;
    while i < 48 {
        // Golden-ratio & plastic-constant Weyl sequences -> uniform organic coverage, zero clumping.
        let fi = (i + 1) as f32;
        let u1 = (fi * 0.618_034) - ((fi * 0.618_034) as u32 as f32);
        let u2 = (fi * 0.754_877_6) - ((fi * 0.754_877_6) as u32 as f32);
        let u3 = (fi * 0.569_840_3) - ((fi * 0.569_840_3) as u32 as f32);

        let y_norm = 0.05 + u1 * 0.90;
        let phase_off = u2;

        // Partition: 16 Far (0..16), 18 Mid (16..34), 14 Near Hero Bolts (34..48)
        let (plane, speed, base_len, thickness, alpha, light) = if i < 16 {
            (
                0u8,
                0.60 + u3 * 0.36,
                24.0 + u3 * 36.0,
                1.0 + u3 * 0.35,
                0.28 + u3 * 0.20,
                0.70,
            )
        } else if i < 34 {
            (
                1u8,
                1.10 + u3 * 0.54,
                58.0 + u3 * 76.0,
                1.55 + u3 * 0.75,
                0.54 + u3 * 0.24,
                0.75,
            )
        } else {
            (
                2u8,
                1.72 + u3 * 0.76,
                105.0 + u3 * 115.0,
                2.10 + u3 * 0.95,
                0.80 + u3 * 0.18,
                0.82,
            )
        };

        // Palette stays strictly within Gallop's signature Cyan / Emerald-Mint / Cobalt-Prism harmony.
        let hue = match i % 6 {
            0 => 0.535, // Electric Cyan (#64D2FF)
            1 => 0.455, // Emerald Mint (#34D399)
            2 => 0.555, // Glacier Cyan
            3 => 0.585, // Cobalt Sky (#60A5FA)
            4 => 0.505, // Aqua-Mint
            _ => 0.615, // Subtle Prism Ice
        };

        arr[i] = ParticleSpec {
            y_norm,
            speed,
            phase_off,
            base_len,
            thickness,
            hue,
            sat: 0.93,
            light,
            alpha,
            plane,
        };
        i += 1;
    }
    arr
}

/// Generate 12 glowing micro-orb "token sparks" with short vapor trails flying Right -> Left.
const fn build_sparks() -> [SparkSpec; 12] {
    let mut arr = [SparkSpec {
        y_norm: 0.5,
        speed: 1.2,
        phase_off: 0.0,
        radius: 2.0,
        tail_len: 20.0,
        hue: 0.54,
        alpha: 0.8,
    }; 12];

    let mut i = 0usize;
    while i < 12 {
        let fi = (i + 7) as f32;
        let u1 = (fi * 0.618_034) - ((fi * 0.618_034) as u32 as f32);
        let u2 = (fi * 0.381_966) - ((fi * 0.381_966) as u32 as f32);
        let u3 = (fi * 0.754_877_6) - ((fi * 0.754_877_6) as u32 as f32);
        let hue = match i % 3 {
            0 => 0.535,
            1 => 0.465,
            _ => 0.575,
        };
        arr[i] = SparkSpec {
            y_norm: 0.08 + u1 * 0.84,
            speed: 1.30 + u3 * 0.95,
            phase_off: u2,
            radius: 1.6 + u3 * 1.2,
            tail_len: 18.0 + u3 * 26.0,
            hue,
            alpha: 0.78 + u3 * 0.20,
        };
        i += 1;
    }
    arr
}

const PARTICLES: [ParticleSpec; 48] = build_particles();
const SPARKS: [SparkSpec; 12] = build_sparks();

#[inline]
fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// Smoothstep in `[0, 1]`.
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Compute Right -> Left head position in local card coordinates `[0, w]`.
#[inline]
fn right_to_left_head_x(w: f32, len: f32, margin: f32, phase: f32, speed: f32, phase_off: f32) -> f32 {
    let travel = w + len + margin * 2.0;
    let prog = fract(phase * speed + phase_off);
    (w + margin) - prog * travel
}

/// Compute edge fade & gentle readability attenuation behind the left-hand throughput digits.
#[inline]
fn spatial_attenuation(head_x_local: f32, y_norm: f32, w: f32, is_broad_flare: bool) -> f32 {
    // Soft entry from right & soft exit at left
    let enter = smoothstep(w + 26.0, w - 34.0, head_x_local);
    let exit = smoothstep(-28.0, 32.0, head_x_local);
    let edge = enter * exit;

    // Protect the giant 46px white digits (`x: 20..225, y: 0.26..0.78`) from harsh washout,
    // while keeping particles/flares clearly visible gliding behind and around them.
    let in_text_x = 1.0 - smoothstep(180.0, 275.0, head_x_local);
    let in_text_y = smoothstep(0.16, 0.34, y_norm) * (1.0 - smoothstep(0.68, 0.86, y_norm));
    let text_mask = in_text_x * in_text_y;
    let dim_factor = if is_broad_flare { 0.50 } else { 0.62 };
    edge * (1.0 - text_mask * (1.0 - dim_factor))
}

/// Paint a crisp 4-point optical lens-flare star centered at `(cx, cy)` using lightweight GPU primitives
/// (layered soft pill glow + diamond blades -> zero heavy Gaussian SDF contention with Metal compute!).
fn paint_star_glint(
    window: &mut Window,
    cx: f32,
    cy: f32,
    arm_x: f32,
    arm_y: f32,
    core_r: f32,
    tint: Hsla,
    white_alpha: f32,
) {
    // Soft concentric optical halo (2 fast alpha quads instead of expensive 2D Gaussian blur pass)
    let outer_rx = core_r * 5.2;
    let outer_ry = core_r * 2.2;
    window.paint_quad(
        fill(
            Bounds {
                origin: point(px(cx - outer_rx), px(cy - outer_ry)),
                size: size(px(outer_rx * 2.0), px(outer_ry * 2.0)),
            },
            hsla(tint.h, tint.s, tint.l, (tint.a * 0.34).min(0.28)),
        )
        .corner_radii(Corners::all(px(outer_ry))),
    );

    // Elongated horizontal anamorphic flare blade (trails slightly longer to the right)
    let mut h_pb = PathBuilder::fill();
    h_pb.move_to(point(px(cx - arm_x), px(cy)));
    h_pb.line_to(point(px(cx), px(cy - core_r * 0.55)));
    h_pb.line_to(point(px(cx + arm_x * 1.45), px(cy)));
    h_pb.line_to(point(px(cx), px(cy + core_r * 0.55)));
    h_pb.close();
    if let Ok(path) = h_pb.build() {
        window.paint_path(path, hsla(0.54, 0.58, 0.96, white_alpha * 0.92));
    }

    // Delicate vertical sparkle blade
    let mut v_pb = PathBuilder::fill();
    v_pb.move_to(point(px(cx), px(cy - arm_y)));
    v_pb.line_to(point(px(cx + core_r * 0.45), px(cy)));
    v_pb.line_to(point(px(cx), px(cy + arm_y)));
    v_pb.line_to(point(px(cx - core_r * 0.45), px(cy)));
    v_pb.close();
    if let Ok(path) = v_pb.build() {
        window.paint_path(path, hsla(0.53, 0.45, 0.98, white_alpha * 0.78));
    }
}

/// Paint the full Slipstream Velocity Field inside the Hero Throughput card bounds.
pub fn paint_velocity_backdrop(
    window: &mut Window,
    bounds: Bounds<Pixels>,
    fx: VelocityRenderParams,
) {
    if !fx.is_visible() {
        return;
    }

    let ox: f32 = bounds.origin.x.into();
    let oy: f32 = bounds.origin.y.into();
    let w: f32 = bounds.size.width.into();
    let h: f32 = bounds.size.height.into();
    if w <= 16.0 || h <= 16.0 {
        return;
    }

    let e = fx.energy.clamp(0.0, 1.0);
    let warp = fx.prefill_warp.clamp(0.0, 1.0);
    let stretch = (0.78 + 0.38 * fx.speed_mult).clamp(0.75, 1.90);
    let breath = 0.86 + 0.14 * (fx.pulse_t * 3.6).sin();

    // Clip every quad, shadow bloom, and path cleanly to the Hero card bounds.
    window.with_content_mask(Some(ContentMask { bounds }), |window| {
        // =====================================================================
        // LAYER 1: Ambient Right-Edge Slipstream Wash + Optical Intake Bloom
        // =====================================================================
        let right_wash_bounds = Bounds {
            origin: point(px(ox + w * 0.20), px(oy)),
            size: size(px(w * 0.80), px(h)),
        };
        let wash_hue = 0.535 + 0.025 * warp;
        window.paint_quad(
            fill(
                right_wash_bounds,
                linear_gradient(
                    270.0, // 270 deg: 0.0 = RIGHT edge -> 1.0 = LEFT edge
                    linear_color_stop(
                        hsla(wash_hue, 0.92, 0.64, (0.17 + 0.07 * warp) * e * breath),
                        0.0,
                    ),
                    linear_color_stop(hsla(wash_hue, 0.92, 0.64, 0.0), 1.0),
                ),
            )
            .corner_radii(Corners {
                top_left: px(0.0),
                bottom_left: px(0.0),
                top_right: px(15.0),
                bottom_right: px(15.0),
            }),
        );

        // Soft optical intake bloom along the right glass edge
        let intake_bloom = Bounds {
            origin: point(px(ox + w - 18.0), px(oy + h * 0.12)),
            size: size(px(20.0), px(h * 0.76)),
        };
        window.paint_shadows(
            intake_bloom,
            Corners::all(px(10.0)),
            &[BoxShadow {
                color: hsla(0.515, 0.96, 0.66, (0.30 + 0.12 * warp) * e * breath),
                offset: point(px(0.0), px(0.0)),
                blur_radius: px(38.0),
                spread_radius: px(4.0),
            }],
        );

        // If macOS Reduce Motion is active, stop at the calm ambient breathing glow.
        if fx.reduce_motion {
            return;
        }

        // =====================================================================
        // LAYER 2: 9 Broad & Razor Anamorphic Lens-Flare Sweeps ("炫光往左侧飞")
        // =====================================================================
        for (idx, fl) in FLARES.iter().enumerate() {
            let len = fl.width * (0.85 + 0.26 * stretch);
            let head_x = right_to_left_head_x(w, len, 76.0, fx.phase, fl.speed, fl.phase_off);
            let cy = fl.y_norm * h;

            let atten = spatial_attenuation(head_x, fl.y_norm, w, true);
            let a = fl.alpha * e * atten * (1.0 + 0.24 * warp);
            if a < 0.008 {
                continue;
            }

            let flare_hue = fl.hue + 0.016 * warp;
            let fh = fl.height * (0.95 + 0.12 * warp);
            let y0 = oy + cy - fh * 0.5;
            let x0 = ox + head_x;

            // 2a. Optical bloom around leading flare front:
            // Keep analytic Gaussian shadow on the 3 broad atmospheric waves (`idx < 3`),
            // and use ultra-fast layered feathered quads on the 6 crisp streaks so GPU compute
            // inference stays at 98%+ peak throughput while Gallop.app animates live!
            if idx < 3 {
                let halo_w = (len * 0.44).max(50.0);
                let halo_bounds = Bounds {
                    origin: point(px(x0 + 3.0), px(y0 + fh * 0.16)),
                    size: size(px(halo_w), px(fh * 0.68)),
                };
                window.paint_shadows(
                    halo_bounds,
                    Corners::all(px(fh * 0.34)),
                    &[BoxShadow {
                        color: hsla(flare_hue, fl.sat, fl.light, (a * 0.90).min(0.45)),
                        offset: point(px(0.0), px(0.0)),
                        blur_radius: px(fl.blur),
                        spread_radius: px(0.0),
                    }],
                );
            } else {
                let halo_h = fh * 2.2;
                let halo_bounds = Bounds {
                    origin: point(px(x0 - 4.0), px(oy + cy - halo_h * 0.5)),
                    size: size(px(len * 0.75), px(halo_h)),
                };
                window.paint_quad(
                    fill(
                        halo_bounds,
                        linear_gradient(
                            90.0,
                            linear_color_stop(hsla(flare_hue, fl.sat, fl.light, a * 0.32), 0.0),
                            linear_color_stop(hsla(flare_hue, fl.sat, fl.light, 0.0), 1.0),
                        ),
                    )
                    .corner_radii(Corners::all(px(halo_h * 0.5))),
                );
            }

            // 2b. Silky tapered light-wave ribbon (90 deg: 0.0 = bright LEFT head, 1.0 = fading RIGHT tail)
            let ribbon_bounds = Bounds {
                origin: point(px(x0), px(y0)),
                size: size(px(len), px(fh)),
            };
            window.paint_quad(
                fill(
                    ribbon_bounds,
                    linear_gradient(
                        90.0,
                        linear_color_stop(hsla(flare_hue, fl.sat, fl.light + 0.06, a.min(0.55)), 0.0),
                        linear_color_stop(hsla(flare_hue, fl.sat, fl.light, 0.0), 1.0),
                    ),
                )
                .corner_radii(Corners::all(px(fh * 0.5))),
            );

            // 2c. Razor-thin anamorphic white-cyan specular core filament along the center axis
            let core_h = (fh * 0.14).clamp(1.3, 2.6);
            let core_len = len * 0.74;
            let core_bounds = Bounds {
                origin: point(px(x0 + 1.0), px(oy + cy - core_h * 0.5)),
                size: size(px(core_len), px(core_h)),
            };
            window.paint_quad(
                fill(
                    core_bounds,
                    linear_gradient(
                        90.0,
                        linear_color_stop(
                            hsla(flare_hue, 0.55, 0.96, (a * 2.3).min(0.84)),
                            0.0,
                        ),
                        linear_color_stop(hsla(flare_hue, 0.85, 0.80, 0.0), 1.0),
                    ),
                )
                .corner_radii(Corners::all(px(core_h * 0.5))),
            );

            // 2d. Travelling 4-point optical star-glint on leading tip
            if fl.has_glint && head_x > -8.0 && head_x < w + 8.0 {
                let twinkle =
                    0.66 + 0.34 * (fx.pulse_t * (5.6 + idx as f32 * 0.9) + idx as f32).sin();
                let glint_a = (a * 2.6 * twinkle).min(0.88);
                if glint_a > 0.06 {
                    paint_star_glint(
                        window,
                        x0 + 3.0,
                        oy + cy,
                        20.0 + 14.0 * stretch,
                        6.5 + 3.2 * twinkle,
                        2.7,
                        hsla(flare_hue, 0.96, 0.78, glint_a * 0.60),
                        glint_a,
                    );
                }
            }
        }

        // =====================================================================
        // LAYER 3A: 48 Three-Plane Parallax Speed-Line Particles ("粒子高速飞掠")
        // =====================================================================
        for p in &PARTICLES {
            let len = p.base_len * stretch;
            let head_x = right_to_left_head_x(w, len, 54.0, fx.phase, p.speed, p.phase_off);
            let cy = p.y_norm * h;

            let atten = spatial_attenuation(head_x, p.y_norm, w, false);
            let a = p.alpha * e * atten * (1.0 + 0.18 * warp);
            if a < 0.015 {
                continue;
            }

            let ph = p.thickness;
            let x0 = ox + head_x;
            let y0 = oy + cy - ph * 0.5;
            let p_hue = p.hue + 0.015 * warp;

            // Mid & Near planes get a lightweight feathered quad bloom (zero Gaussian SDF GPU stall!)
            if p.plane >= 1 {
                let glow_h = if p.plane == 2 { ph * 3.4 } else { ph * 2.4 };
                let glow_w = if p.plane == 2 { len * 0.55 } else { len * 0.42 };
                let glow_alpha = if p.plane == 2 { a * 0.30 } else { a * 0.18 };
                let glow_bounds = Bounds {
                    origin: point(px(x0 - 2.0), px(oy + cy - glow_h * 0.5)),
                    size: size(px(glow_w), px(glow_h)),
                };
                window.paint_quad(
                    fill(
                        glow_bounds,
                        linear_gradient(
                            90.0,
                            linear_color_stop(hsla(p_hue, p.sat, p.light, glow_alpha.min(0.38)), 0.0),
                            linear_color_stop(hsla(p_hue, p.sat, p.light, 0.0), 1.0),
                        ),
                    )
                    .corner_radii(Corners::all(px(glow_h * 0.5))),
                );
            }

            // Main directional streak: bright head at LEFT (0.0), fading wake to RIGHT (1.0)
            let streak_bounds = Bounds {
                origin: point(px(x0), px(y0)),
                size: size(px(len), px(ph)),
            };
            window.paint_quad(
                fill(
                    streak_bounds,
                    linear_gradient(
                        90.0,
                        linear_color_stop(hsla(p_hue, p.sat, p.light, a.min(0.96)), 0.0),
                        linear_color_stop(hsla(p_hue, p.sat, p.light, 0.0), 1.0),
                    ),
                )
                .corner_radii(Corners::all(px(ph * 0.5))),
            );

            // Near-plane hero photon bolts get a blazing white-hot micro-core at the leading tip
            if p.plane == 2 {
                let tip_w = (7.0 + 4.0 * stretch).min(len * 0.26);
                let tip_bounds = Bounds {
                    origin: point(px(x0), px(y0)),
                    size: size(px(tip_w), px(ph)),
                };
                window.paint_quad(
                    fill(
                        tip_bounds,
                        linear_gradient(
                            90.0,
                            linear_color_stop(hsla(0.54, 0.32, 0.99, (a * 1.15).min(0.98)), 0.0),
                            linear_color_stop(hsla(p_hue, 0.90, 0.80, 0.0), 1.0),
                        ),
                    )
                    .corner_radii(Corners::all(px(ph * 0.5))),
                );
            }
        }

        // =====================================================================
        // LAYER 3B: 12 Glowing Token-Spark Orbs with Short Vapor Trails
        // =====================================================================
        for s in &SPARKS {
            let tail = s.tail_len * (0.85 + 0.30 * stretch);
            let head_x = right_to_left_head_x(w, tail, 36.0, fx.phase, s.speed, s.phase_off);
            let cy = s.y_norm * h;
            let atten = spatial_attenuation(head_x, s.y_norm, w, false);
            let a = s.alpha * e * atten;
            if a < 0.02 {
                continue;
            }

            let sx = ox + head_x;
            let sy = oy + cy;
            let r = s.radius;

            // Lightweight soft spark halo quad
            let halo_r = r * 2.8;
            window.paint_quad(
                fill(
                    Bounds {
                        origin: point(px(sx - halo_r), px(sy - halo_r)),
                        size: size(px(halo_r * 2.0), px(halo_r * 2.0)),
                    },
                    hsla(s.hue, 0.96, 0.74, (a * 0.28).min(0.32)),
                )
                .corner_radii(Corners::all(px(halo_r))),
            );

            // Short feathered vapor tail extending to the right
            window.paint_quad(
                fill(
                    Bounds {
                        origin: point(px(sx), px(sy - r * 0.55)),
                        size: size(px(tail), px(r * 1.1)),
                    },
                    linear_gradient(
                        90.0,
                        linear_color_stop(hsla(s.hue, 0.92, 0.78, a * 0.72), 0.0),
                        linear_color_stop(hsla(s.hue, 0.92, 0.72, 0.0), 1.0),
                    ),
                )
                .corner_radii(Corners::all(px(r * 0.55))),
            );

            // Bright crisp spark bead at leading edge
            window.paint_quad(
                fill(
                    Bounds {
                        origin: point(px(sx - r * 0.85), px(sy - r * 0.85)),
                        size: size(px(r * 1.7), px(r * 1.7)),
                    },
                    hsla(0.535, 0.30, 0.99, a.min(0.98)),
                )
                .corner_radii(Corners::all(px(r * 0.85))),
            );
        }

        // =====================================================================
        // LAYER 4: Subtle Left-Side Readability Cushion Behind Giant 46px Digits
        // =====================================================================
        let cushion_bounds = Bounds {
            origin: point(px(ox), px(oy)),
            size: size(px(260.0f32.min(w * 0.42)), px(h)),
        };
        window.paint_quad(
            fill(
                cushion_bounds,
                linear_gradient(
                    90.0,
                    linear_color_stop(hsla(0.62, 0.25, 0.08, 0.34 * e), 0.0),
                    linear_color_stop(hsla(0.62, 0.25, 0.08, 0.0), 1.0),
                ),
            )
            .corner_radii(Corners {
                top_left: px(15.0),
                bottom_left: px(15.0),
                top_right: px(0.0),
                bottom_right: px(0.0),
            }),
        );

        // =====================================================================
        // LAYER 5: Synchronized Top & Bottom Border-Beam Sweeps (Right -> Left)
        // =====================================================================
        let beam_specs = [
            // (y_offset, speed, phase_off, len, hue)
            (0.0f32, 0.95f32, 0.12f32, 225.0f32, 0.535f32),
            (0.0f32, 1.42f32, 0.64f32, 155.0f32, 0.465f32),
            (h - 1.6, 1.14f32, 0.38f32, 210.0f32, 0.545f32),
        ];
        for (y_off, b_spd, b_off, b_len, b_hue) in beam_specs {
            let len = b_len * (0.85 + 0.22 * stretch);
            let travel = w + len + 40.0;
            let prog = fract(fx.phase * b_spd + b_off);
            let raw_bx = (w - 14.0) - prog * travel;
            // Clamp beam strictly inside the straight rim between the 15px rounded corners
            let x_start = raw_bx.max(15.0);
            let x_end = (raw_bx + len).min(w - 15.0);
            if x_end - x_start < 6.0 {
                continue;
            }
            let edge_a = smoothstep(w - 12.0, w - 42.0, raw_bx)
                * smoothstep(-len + 24.0, 26.0, raw_bx);
            let ba = (0.82 + 0.16 * warp) * e * edge_a;
            if ba < 0.02 {
                continue;
            }
            let clamped_len = x_end - x_start;
            let glow_y = if y_off < 1.0 { oy } else { oy + h - 4.2 };
            window.paint_quad(
                fill(
                    Bounds {
                        origin: point(px(ox + x_start), px(glow_y)),
                        size: size(px(clamped_len), px(4.2)),
                    },
                    linear_gradient(
                        90.0,
                        linear_color_stop(hsla(b_hue, 0.95, 0.72, ba * 0.30), 0.0),
                        linear_color_stop(hsla(b_hue, 0.95, 0.68, 0.0), 1.0),
                    ),
                )
                .corner_radii(Corners::all(px(2.0))),
            );
            let b_bounds = Bounds {
                origin: point(px(ox + x_start), px(oy + y_off)),
                size: size(px(clamped_len), px(1.6)),
            };
            window.paint_quad(
                fill(
                    b_bounds,
                    linear_gradient(
                        90.0,
                        linear_color_stop(hsla(b_hue, 0.65, 0.94, ba), 0.0),
                        linear_color_stop(hsla(b_hue, 0.95, 0.68, 0.0), 1.0),
                    ),
                )
                .corner_radii(Corners::all(px(1.0))),
            );
        }
    });
}

/// Paint the pulsing luminous live-emitter beacon at the right-most point of the sparkline.
pub fn paint_sparkline_emitter(
    window: &mut Window,
    tip_x: f32,
    tip_y: f32,
    fx: VelocityRenderParams,
) {
    if !fx.is_visible() {
        return;
    }
    let e = fx.energy.clamp(0.0, 1.0);
    let pulse = 0.78 + 0.22 * (fx.pulse_t * 6.5).sin();
    let hue = 0.535 + 0.02 * fx.prefill_warp;

    // Outer breathing optical halo
    let halo_r = 4.5 + 2.4 * pulse;
    window.paint_shadows(
        Bounds {
            origin: point(px(tip_x - halo_r), px(tip_y - halo_r)),
            size: size(px(halo_r * 2.0), px(halo_r * 2.0)),
        },
        Corners::all(px(halo_r)),
        &[BoxShadow {
            color: hsla(hue, 0.96, 0.70, 0.82 * e * pulse),
            offset: point(px(0.0), px(0.0)),
            blur_radius: px(13.0),
            spread_radius: px(1.0),
        }],
    );

    // Translucent cyan ring
    let ring_r = 4.2 + 1.2 * pulse;
    window.paint_quad(
        fill(
            Bounds {
                origin: point(px(tip_x - ring_r), px(tip_y - ring_r)),
                size: size(px(ring_r * 2.0), px(ring_r * 2.0)),
            },
            hsla(hue, 0.95, 0.74, 0.34 * e),
        )
        .corner_radii(Corners::all(px(ring_r))),
    );

    // Pure white-hot center emitter dot
    let dot_r = 2.4;
    window.paint_quad(
        fill(
            Bounds {
                origin: point(px(tip_x - dot_r), px(tip_y - dot_r)),
                size: size(px(dot_r * 2.0), px(dot_r * 2.0)),
            },
            hsla(hue, 0.30, 0.99, 0.98 * e),
        )
        .corner_radii(Corners::all(px(dot_r))),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_velocity_envelope_ramp_coast_and_zero_idle_overhead() {
        let mut st = VelocityFxState::new();

        // Idle start -> no animation frame requested
        let (p0, need0) = st.step_with_dt(0.016, false, false, 0.0, 0.0);
        assert!(!need0);
        assert!(!p0.is_visible());

        // Ramp up during generation (~250ms = 16 frames @ 60Hz)
        let mut prev_phase = 0.0f32;
        for _ in 0..16 {
            let (p, need) = st.step_with_dt(0.016, true, false, 58.0, 1020.0);
            assert!(need);
            assert!(p.phase > prev_phase, "phase must advance monotonically");
            prev_phase = p.phase;
        }
        assert!(st.energy > 0.88, "energy should ignite quickly: {}", st.energy);

        // Fluctuating tok/s must NEVER cause phase to jump backward
        for &tok in &[120.0, 25.0, 95.0, 10.0, 80.0] {
            let (p, _) = st.step_with_dt(0.016, true, false, tok, 1000.0);
            assert!(p.phase > prev_phase);
            prev_phase = p.phase;
        }

        // Prefill Warp mode boosts speed_mult & prefill_warp
        for _ in 0..20 {
            st.step_with_dt(0.016, true, true, 0.0, 1130.0);
        }
        assert!(st.prefill_warp > 0.85);
        assert!(st.speed_mult > 2.0, "prefill warp should accelerate streaks");

        // Coast down smoothly after generation ends, eventually returning to 0% idle
        let (p_coast, need_coast) = st.step_with_dt(0.016, false, false, 0.0, 0.0);
        assert!(need_coast && p_coast.energy > 0.5, "must coast smoothly, not hard-cut");
        for _ in 0..150 {
            st.step_with_dt(0.016, false, false, 0.0, 0.0);
        }
        let (p_end, need_end) = st.step_with_dt(0.016, false, false, 0.0, 0.0);
        assert!(!need_end, "must stop requesting frames when fully settled");
        assert!(!p_end.is_visible());
    }

    #[test]
    fn test_right_to_left_flight_direction_and_uniform_lanes() {
        let w = 732.0f32;
        // Every flare, particle, and spark moves strictly Right -> Left (decreasing x)
        for fl in &FLARES {
            assert!(fl.y_norm > 0.04 && fl.y_norm < 0.96);
            let x0 = right_to_left_head_x(w, fl.width, 76.0, 0.10, fl.speed, fl.phase_off);
            let x1 = right_to_left_head_x(w, fl.width, 76.0, 0.11, fl.speed, fl.phase_off);
            // If it didn't wrap across the boundary, x1 must be strictly left of x0
            if (x1 - x0).abs() < w * 0.5 {
                assert!(x1 < x0, "flare must move right -> left");
            }
        }
        let mut upper_half = 0usize;
        let mut lower_half = 0usize;
        for p in &PARTICLES {
            assert!(p.y_norm >= 0.05 && p.y_norm <= 0.95);
            if p.y_norm < 0.5 {
                upper_half += 1;
            } else {
                lower_half += 1;
            }
        }
        assert!(upper_half >= 18 && lower_half >= 18, "balanced vertical particle distribution");
    }
}
