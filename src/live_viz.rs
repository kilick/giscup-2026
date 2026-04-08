//! Real-time SSE visualization dashboard for debugging the SA search.
//!
//! Embeds a tiny HTTP server on localhost that streams solver state to a
//! browser-based dashboard via Server-Sent Events.  Zero new crate deps —
//! uses only `std::net` for the server.
//!
//! # Usage
//!
//! ```bash
//! cargo run --release -- --input data/test.json --output out.txt \
//!     --tau 0.5 --k 25 --spacing 5.0 --live-viz
//! # Open http://127.0.0.1:9876/ in a browser
//! ```

use crate::geometry::Polygon;
use std::fmt::Write as FmtWrite;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ─── Snapshot types ──────────────────────────────────────────────────────────

/// Tile info for visualization.
#[derive(Clone)]
pub struct VizTile {
    pub id: usize,
    /// Tile bounds [min_x, min_y, max_x, max_y]
    pub bounds: [f64; 4],
    pub n_buildings: usize,
    pub n_candidates: usize,
    pub k_budget: usize,
    pub score: usize,
}

/// Lightweight snapshot of solver state, designed for cheap construction.
/// All coordinates are world-space; the JS dashboard transforms them.
#[derive(Clone)]
pub struct VizSnapshot {
    pub tau: f64,
    pub k: usize,
    pub phase: VizPhase,
    pub iteration: u64,
    pub temperature: f64,
    pub score: usize,
    pub best_score: usize,
    pub n_buildings: usize,
    /// Antenna positions (current solution), world coords.
    pub antennas: Vec<[f64; 2]>,
    /// Per-building coverage fraction (0.0–1.0).
    pub coverage: Vec<f64>,
    /// Cumulative move stats since SA started.
    pub moves_total: u64,
    pub moves_accepted: u64,
    /// [slide, targeted, global, swap]
    pub moves_by_type: [u64; 4],
    /// [slide, targeted, global, swap]
    pub accepted_by_type: [u64; 4],
    /// Seconds since SA phase started.
    pub elapsed_secs: f64,
    /// Levy flight scale (absolute distance, 0 = uniform random).
    pub levy_scale: f64,
    /// Tile layout (sent once when tiling is active).
    pub tiles: Option<Vec<VizTile>>,
    /// Last accepted move: (from_x, from_y, to_x, to_y, move_type_idx)
    pub last_move: Option<([f64; 2], [f64; 2], u8)>,
    /// Number of buildings newly serviced since last snapshot
    pub newly_serviced: u32,
    /// Time budget in seconds (0 = not set)
    pub time_budget: f64,
    /// Recent accepted move deltas (for understanding acceptance patterns).
    /// Each entry: (binary_delta, frac_delta, temperature, accepted)
    pub recent_deltas: Vec<(i64, f64, f64, bool)>,
    /// Per-antenna "uniqueness" — fraction of samples only this antenna covers.
    /// High = critical antenna, low = redundant.
    pub antenna_uniqueness: Vec<f64>,
    /// Count of near-threshold buildings (coverage in [τ-0.2, τ))
    pub near_threshold_count: usize,
    /// Count of stagnant iterations (no improvement)
    pub stagnant_iters: u64,
}

#[derive(Clone, Debug)]
pub enum VizPhase {
    Greedy,
    GRASP,
    SA,
    SATimed,
    SARestart { restart_num: u32 },
    CrossPollination,
    Corridor,
    VerificationRescue,
    ParallelSA,
}

impl VizPhase {
    fn as_str(&self) -> &'static str {
        match self {
            VizPhase::Greedy => "greedy",
            VizPhase::GRASP => "grasp",
            VizPhase::SA => "sa",
            VizPhase::SATimed => "sa_timed",
            VizPhase::SARestart { .. } => "sa_restart",
            VizPhase::CrossPollination => "cross_pollinate",
            VizPhase::Corridor => "corridor",
            VizPhase::VerificationRescue => "verify_rescue",
            VizPhase::ParallelSA => "parallel_sa",
        }
    }

    /// Human-readable description for the dashboard
    pub fn description(&self) -> &'static str {
        match self {
            VizPhase::Greedy => "1. Greedy — placing antennas by marginal gain",
            VizPhase::GRASP => "2. GRASP — randomized multi-start construction",
            VizPhase::SA => "3. SA — simulated annealing refinement",
            VizPhase::SATimed => "3. SA — simulated annealing (timed)",
            VizPhase::SARestart { .. } => "3. SA — restart with perturbation",
            VizPhase::CrossPollination => "3a. Cross-pollination — seed from larger-k",
            VizPhase::Corridor => "3b. Corridor — re-optimize 3 antennas at a time",
            VizPhase::VerificationRescue => "4. Verify — exact check + rescue borderline",
            VizPhase::ParallelSA => "5. Parallel SA — multi-worker improvement",
        }
    }
}

impl VizSnapshot {
    /// Build a "minimal" snapshot for phase-summary pushes (e.g. post-greedy
    /// or end-of-SA-round in the tiled solver), where most SA-loop fields
    /// (move stats, temperature, recent deltas, etc.) aren't tracked.
    /// `serviced` is a sparse set of building IDs known to meet τ; the
    /// returned `coverage` vec is `1.0` at those IDs and `0.0` elsewhere.
    pub fn minimal(
        tau: f64,
        k: usize,
        phase: VizPhase,
        iteration: u64,
        score: usize,
        n_buildings: usize,
        antennas: Vec<[f64; 2]>,
        serviced: &[usize],
        elapsed_secs: f64,
    ) -> Self {
        let mut coverage = vec![0.0_f64; n_buildings];
        for &id in serviced {
            if id < n_buildings { coverage[id] = 1.0; }
        }
        VizSnapshot {
            tau, k, phase, iteration,
            temperature: 0.0,
            score, best_score: score, n_buildings,
            antennas, coverage,
            moves_total: 0, moves_accepted: 0,
            moves_by_type: [0; 4], accepted_by_type: [0; 4],
            elapsed_secs, levy_scale: 0.0,
            tiles: None,
            last_move: None, newly_serviced: 0, time_budget: 0.0,
            recent_deltas: Vec::new(), antenna_uniqueness: Vec::new(),
            near_threshold_count: 0, stagnant_iters: 0,
        }
    }

    /// Serialize to JSON without serde.  Follows the same hand-rolled pattern
    /// used in `animate.rs`.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(4096);
        s.push('{');
        write!(s, "\"phase\":\"{}\",\"phase_desc\":\"{}\",", self.phase.as_str(), self.phase.description()).unwrap();
        match &self.phase {
            VizPhase::SARestart { restart_num } => {
                write!(s, "\"restart_num\":{},", restart_num).unwrap();
            }
            _ => {}
        }
        write!(
            s,
            "\"tau\":{:.2},\"k\":{},\"iter\":{},\"temp\":{:.6},\
             \"score\":{},\"best\":{},\"n\":{},\"elapsed\":{:.2},",
            self.tau, self.k, self.iteration, self.temperature,
            self.score, self.best_score, self.n_buildings, self.elapsed_secs,
        ).unwrap();

        // Move stats
        write!(
            s,
            "\"moves_total\":{},\"moves_accepted\":{},\
             \"moves_by_type\":[{},{},{},{}],\"accepted_by_type\":[{},{},{},{}],",
            self.moves_total, self.moves_accepted,
            self.moves_by_type[0], self.moves_by_type[1], self.moves_by_type[2], self.moves_by_type[3],
            self.accepted_by_type[0], self.accepted_by_type[1], self.accepted_by_type[2], self.accepted_by_type[3],
        ).unwrap();

        write!(s, "\"levy_scale\":{:.1},", self.levy_scale).unwrap();

        // Antennas
        s.push_str("\"antennas\":[");
        for (i, a) in self.antennas.iter().enumerate() {
            if i > 0 { s.push(','); }
            write!(s, "[{:.4},{:.4}]", a[0], a[1]).unwrap();
        }
        s.push_str("],");

        // Coverage
        s.push_str("\"coverage\":[");
        for (i, c) in self.coverage.iter().enumerate() {
            if i > 0 { s.push(','); }
            write!(s, "{:.3}", c).unwrap();
        }
        s.push_str("]");

        // Last move info
        if let Some((from, to, mtype)) = &self.last_move {
            write!(s, ",\"move_from\":[{:.4},{:.4}],\"move_to\":[{:.4},{:.4}],\"move_type\":{}",
                from[0], from[1], to[0], to[1], mtype).unwrap();
        }
        if self.newly_serviced > 0 {
            write!(s, ",\"newly_serviced\":{}", self.newly_serviced).unwrap();
        }
        if self.time_budget > 0.0 {
            write!(s, ",\"time_budget\":{:.1}", self.time_budget).unwrap();
        }

        // Search state for understanding exploration behavior
        write!(s, ",\"near_threshold\":{},\"stagnant\":{}",
            self.near_threshold_count, self.stagnant_iters).unwrap();

        // Antenna uniqueness (how critical each antenna is)
        if !self.antenna_uniqueness.is_empty() {
            s.push_str(",\"uniqueness\":[");
            for (i, &u) in self.antenna_uniqueness.iter().enumerate() {
                if i > 0 { s.push(','); }
                write!(s, "{:.3}", u).unwrap();
            }
            s.push(']');
        }

        // Recent deltas (last N accepted/rejected moves for pattern analysis)
        if !self.recent_deltas.is_empty() {
            s.push_str(",\"deltas\":[");
            for (i, &(bd, fd, temp, acc)) in self.recent_deltas.iter().enumerate() {
                if i > 0 { s.push(','); }
                write!(s, "[{},{:.4},{:.4},{}]", bd, fd, temp, if acc { 1 } else { 0 }).unwrap();
            }
            s.push(']');
        }

        // Tiles (optional, sent when tiling is active)
        if let Some(ref tiles) = self.tiles {
            s.push_str(",\"tiles\":[");
            for (i, t) in tiles.iter().enumerate() {
                if i > 0 { s.push(','); }
                write!(s, "{{\"id\":{},\"bounds\":[{:.2},{:.2},{:.2},{:.2}],\"n\":{},\"cands\":{},\"k\":{},\"score\":{}}}",
                    t.id, t.bounds[0], t.bounds[1], t.bounds[2], t.bounds[3],
                    t.n_buildings, t.n_candidates, t.k_budget, t.score
                ).unwrap();
            }
            s.push(']');
        }

        s.push('}');
        s
    }
}

// ─── Channel ─────────────────────────────────────────────────────────────────

/// Sender side of the viz channel.  Thread-safe (`Sync + Send`).
///
/// `try_send` is designed to be called every SA iteration.  The time-based
/// throttle ensures only ~20 snapshots/sec actually get serialized.  The
/// fast-path (throttled) costs one `Instant::elapsed()` + one atomic load
/// (~20-40 ns).
/// Slot holds the latest snapshot plus a monotonically incrementing generation
/// counter.  Receivers track the last generation they've forwarded so that:
///   - reads are non-destructive (the slot retains the latest state for the
///     next browser tab to connect)
///   - duplicate sends to the same browser are skipped
struct Slot {
    gen: u64,
    snapshot: Option<VizSnapshot>,
}

pub struct VizSender {
    slot: Arc<Mutex<Slot>>,
    min_interval_nanos: u64,
    last_send_nanos: AtomicU64,
    epoch: Instant,
}

/// Receiver side, owned by the HTTP server thread.
#[derive(Clone)]
pub struct VizReceiver {
    slot: Arc<Mutex<Slot>>,
}

/// Create a sender/receiver pair with the given target update rate.
pub fn viz_channel(hz: u32) -> (VizSender, VizReceiver) {
    let slot = Arc::new(Mutex::new(Slot { gen: 0, snapshot: None }));
    let interval_nanos = 1_000_000_000u64 / hz.max(1) as u64;
    let epoch = Instant::now();
    (
        VizSender {
            slot: Arc::clone(&slot),
            min_interval_nanos: interval_nanos,
            last_send_nanos: AtomicU64::new(0),
            epoch,
        },
        VizReceiver { slot },
    )
}

impl VizSender {
    fn store(&self, snapshot: VizSnapshot) {
        if let Ok(mut slot) = self.slot.lock() {
            slot.gen = slot.gen.wrapping_add(1);
            slot.snapshot = Some(snapshot);
        }
    }

    /// Attempt to send a snapshot.  Returns immediately (no-op) if the
    /// throttle interval hasn't elapsed since the last successful send.
    pub fn try_send(&self, snapshot: VizSnapshot) {
        self.store(snapshot);
    }

    /// Returns true if enough time has passed since the last send.
    /// Call this BEFORE constructing the snapshot to avoid allocating
    /// Vec data that will just be thrown away.
    pub fn should_send(&self) -> bool {
        let now_nanos = self.epoch.elapsed().as_nanos() as u64;
        let last = self.last_send_nanos.load(Ordering::Relaxed);
        if now_nanos.saturating_sub(last) < self.min_interval_nanos {
            return false;
        }
        self.last_send_nanos.store(now_nanos, Ordering::Relaxed);
        true
    }

    /// Force-send a snapshot regardless of throttle (for phase transitions).
    pub fn force_send(&self, snapshot: VizSnapshot) {
        let now_nanos = self.epoch.elapsed().as_nanos() as u64;
        self.last_send_nanos.store(now_nanos, Ordering::Relaxed);
        self.store(snapshot);
    }
}

impl VizReceiver {
    /// Non-blocking, non-destructive read.  Returns `Some((gen, snapshot))` if
    /// the slot's generation differs from `last_seen_gen`; otherwise `None`.
    /// `None` for `last_seen_gen` means "I haven't seen anything yet" — use
    /// this on a fresh SSE connection so the latest snapshot is always sent.
    fn peek_if_newer(&self, last_seen_gen: Option<u64>) -> Option<(u64, VizSnapshot)> {
        let slot = self.slot.lock().ok()?;
        if Some(slot.gen) != last_seen_gen {
            slot.snapshot.as_ref().map(|s| (slot.gen, s.clone()))
        } else {
            None
        }
    }
}

// ─── JSON helpers ────────────────────────────────────────────────────────────

/// Serialize buildings as JSON with world-space coordinates.
/// Output: `[{id:0, pts:[[x,y], ...]}, ...]`
pub fn buildings_to_json(buildings: &[Polygon]) -> String {
    let mut out = String::from("[");
    for (i, poly) in buildings.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push('{');
        write!(out, "\"id\":{},\"pts\":[", poly.id).unwrap();
        for (j, v) in poly.vertices.iter().enumerate() {
            if j > 0 { out.push(','); }
            write!(out, "[{:.4},{:.4}]", v.x, v.y).unwrap();
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

/// Compute and serialize the world→canvas transform parameters as JSON.
pub fn transform_to_json(buildings: &[Polygon], canvas: usize, padding: f64) -> String {
    let draw = canvas as f64 - padding * 2.0;
    let (mut mn_x, mut mn_y) = (f64::INFINITY, f64::INFINITY);
    let (mut mx_x, mut mx_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for poly in buildings {
        for v in &poly.vertices {
            mn_x = mn_x.min(v.x);
            mn_y = mn_y.min(v.y);
            mx_x = mx_x.max(v.x);
            mx_y = mx_y.max(v.y);
        }
    }
    let w = (mx_x - mn_x).max(1.0);
    let h = (mx_y - mn_y).max(1.0);
    let scale = (draw / w).min(draw / h);
    format!(
        "{{\"min_x\":{:.4},\"min_y\":{:.4},\"scale\":{:.6},\"pad\":{:.1},\"draw_h\":{:.1}}}",
        mn_x, mn_y, scale, padding, draw
    )
}

// ─── HTTP / SSE server ───────────────────────────────────────────────────────

/// Embedded HTTP server that serves the dashboard HTML and streams SSE events.
pub struct LiveVizServer {
    port: u16,
    receiver: VizReceiver,
    dashboard_html: String,
}

impl LiveVizServer {
    /// Construct the server.  `buildings_json` and `transform_json` are baked
    /// into the HTML at construction time (same pattern as `animate.rs`).
    pub fn new(
        port: u16,
        receiver: VizReceiver,
        buildings_json: &str,
        transform_json: &str,
        canvas_px: usize,
    ) -> Self {
        let template = include_str!("live_viz_dashboard.html");
        let dashboard_html = template
            .replace("/*BUILDINGS_JSON*/", buildings_json)
            .replace("/*TRANSFORM_JSON*/", transform_json)
            .replace("/*CANVAS_PX*/", &canvas_px.to_string());
        Self { port, receiver, dashboard_html }
    }

    /// Run the server (blocking — call from a spawned thread).
    ///
    /// SSE connections are handled on their own thread so the accept loop
    /// stays free to serve HTML pages and handle browser reconnections.
    pub fn run(self) {
        let listener = match TcpListener::bind(format!("127.0.0.1:{}", self.port)) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[live-viz] Failed to bind port {}: {}", self.port, e);
                return;
            }
        };
        eprintln!("[live-viz] Dashboard: http://127.0.0.1:{}/", self.port);

        let receiver = self.receiver;
        let dashboard_html = self.dashboard_html;

        for stream in listener.incoming() {
            match stream {
                Ok(mut s) => {
                    // Set a read timeout so we don't block forever on
                    // keep-alive connections that never send a request.
                    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut buf = [0u8; 2048];
                    let n = s.read(&mut buf).unwrap_or(0);
                    let request = String::from_utf8_lossy(&buf[..n]);
                    let first_line = request.lines().next().unwrap_or("");

                    if first_line.starts_with("GET /events") {
                        // Spawn a thread for the SSE stream so the accept
                        // loop can keep serving other requests.
                        let rx = receiver.clone();
                        std::thread::spawn(move || {
                            Self::handle_sse_static(rx, s);
                        });
                    } else if first_line.starts_with("GET / ")
                        || first_line.starts_with("GET / HTTP")
                        || first_line == "GET /"
                    {
                        Self::serve_html_static(&dashboard_html, &mut s);
                    } else {
                        Self::serve_404_static(&mut s);
                    }
                }
                Err(_) => continue,
            }
        }
    }

    fn serve_html_static(dashboard_html: &str, stream: &mut TcpStream) {
        let response = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/html; charset=utf-8\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\
             \r\n",
            dashboard_html.len()
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.write_all(dashboard_html.as_bytes());
        let _ = stream.flush();
        let _ = stream.shutdown(std::net::Shutdown::Both);
    }

    fn handle_sse_static(receiver: VizReceiver, mut stream: TcpStream) {
        let headers = "HTTP/1.1 200 OK\r\n\
                       Content-Type: text/event-stream\r\n\
                       Cache-Control: no-cache\r\n\
                       Access-Control-Allow-Origin: *\r\n\
                       Connection: keep-alive\r\n\
                       \r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();

        // Stream snapshots until the connection breaks.  Track the last
        // generation we forwarded so we don't repeat the same snapshot, but
        // ALSO so a freshly-connecting browser always picks up whatever's
        // currently in the slot.
        let mut last_seen_gen: Option<u64> = None;
        loop {
            if let Some((gen, snapshot)) = receiver.peek_if_newer(last_seen_gen) {
                last_seen_gen = Some(gen);
                let json = snapshot.to_json();
                let msg = format!("data: {}\n\n", json);
                if stream.write_all(msg.as_bytes()).is_err() {
                    break;
                }
                if stream.flush().is_err() {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn serve_404_static(stream: &mut TcpStream) {
        let response = "HTTP/1.1 404 Not Found\r\n\
                        Content-Length: 0\r\n\
                        Connection: close\r\n\
                        \r\n";
        let _ = stream.write_all(response.as_bytes());
    }
}
