use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Write},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

const GRBL_RX_BUFFER_LIMIT: usize = 120;

#[derive(Clone, Debug)]
pub struct MachineTelemetry {
    pub connected: bool,
    pub state: String,
    pub wpos: [f64; 4],
    pub mpos: [f64; 4],
    pub wco: [f64; 4],
    pub is_streaming: bool,
    pub lines_sent: usize,
    pub lines_total: usize,
    pub last_message: String,
    pub probe_points: Vec<[f64; 3]>,
}

impl Default for MachineTelemetry {
    fn default() -> Self {
        Self {
            connected: false,
            state: "Disconnected".into(),
            wpos: [0.0; 4],
            mpos: [0.0; 4],
            wco: [0.0; 4],
            is_streaming: false,
            lines_sent: 0,
            lines_total: 0,
            last_message: "Select a USB serial port to connect.".into(),
            probe_points: Vec::new(),
        }
    }
}

pub enum SenderCmd {
    SendLine(String),
    RealtimeByte(u8),
    StartJob(Vec<String>),
    StopJob,
    Disconnect,
}

pub struct GrblController {
    pub telemetry: Arc<Mutex<MachineTelemetry>>,
    cmd_tx: Option<Sender<SenderCmd>>,
    stop_flag: Arc<AtomicBool>,
}

impl Default for GrblController {
    fn default() -> Self {
        Self {
            telemetry: Arc::new(Mutex::new(MachineTelemetry::default())),
            cmd_tx: None,
            stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl GrblController {
    pub fn list_ports() -> Vec<String> {
        serialport::available_ports()
            .unwrap_or_default()
            .into_iter()
            .map(|p| p.port_name)
            .collect()
    }

    pub fn is_connected(&self) -> bool {
        self.telemetry.lock().unwrap().connected
    }

    pub fn connect(&mut self, port_name: &str, baud_rate: u32) {
        self.disconnect();

        let port = match serialport::new(port_name, baud_rate)
            .timeout(Duration::from_millis(25))
            .open()
        {
            Ok(p) => p,
            Err(e) => {
                let mut t = self.telemetry.lock().unwrap();
                t.connected = false;
                t.last_message = format!("Open failed: {e}");
                return;
            }
        };

        let Ok(mut writer) = port.try_clone() else {
            self.telemetry.lock().unwrap().last_message = "Failed to clone serial port.".into();
            return;
        };

        let (tx, rx): (Sender<SenderCmd>, Receiver<SenderCmd>) = mpsc::channel();
        self.cmd_tx = Some(tx);
        self.stop_flag.store(false, Ordering::SeqCst);

        let telemetry = Arc::clone(&self.telemetry);
        let stop_flag = Arc::clone(&self.stop_flag);
        let port_label = port_name.to_string();

        {
            let mut t = telemetry.lock().unwrap();
            t.connected = true;
            t.state = "Connecting...".into();
            t.last_message = format!("Connected to {port_label} @ {baud_rate}");
        }
        thread::spawn(move || {
            let mut reader = BufReader::new(port);
            let mut line_buf = String::new();

            let _ = writer.write_all(b"\r\n\r\n");
            let _ = writer.flush();

            let mut job_queue: VecDeque<String> = VecDeque::new();
            let mut in_flight_lens: VecDeque<usize> = VecDeque::new();
            let mut in_flight_bytes: usize = 0;
            let mut last_poll = Instant::now();

            while !stop_flag.load(Ordering::SeqCst) {
                while let Ok(cmd) = rx.try_recv() {
                    match cmd {
                        SenderCmd::Disconnect => {
                            stop_flag.store(true, Ordering::SeqCst);
                        }
                        SenderCmd::RealtimeByte(b) => {
                            let _ = writer.write_all(&[b]);
                            let _ = writer.flush();
                            if b == 0x18 {
                                job_queue.clear();
                                in_flight_lens.clear();
                                in_flight_bytes = 0;
                                let mut t = telemetry.lock().unwrap();
                                t.is_streaming = false;
                                t.last_message = "Soft Reset (0x18) sent.".into();
                            }
                        }
                        SenderCmd::SendLine(raw) => {
                            let clean = raw.trim();
                            if !clean.is_empty() {
                                let payload = format!("{clean}\n");
                                let _ = writer.write_all(payload.as_bytes());
                                let _ = writer.flush();
                            }
                        }
                        SenderCmd::StartJob(lines) => {
                            job_queue.clear();
                            in_flight_lens.clear();
                            in_flight_bytes = 0;
                            for l in lines {
                                let trimmed = l.trim();
                                if !trimmed.is_empty() && !trimmed.starts_with(';') {
                                    job_queue.push_back(trimmed.to_string());
                                }
                            }
                            let total = job_queue.len();
                            let mut t = telemetry.lock().unwrap();
                            t.is_streaming = total > 0;
                            t.lines_sent = 0;
                            t.lines_total = total;
                            t.last_message = format!("Streaming {total} G-code blocks...");
                        }
                        SenderCmd::StopJob => {
                            job_queue.clear();
                            in_flight_lens.clear();
                            in_flight_bytes = 0;
                            let _ = writer.write_all(b"!");
                            let _ = writer.flush();
                            let mut t = telemetry.lock().unwrap();
                            t.is_streaming = false;
                            t.last_message = "Job stopped & Feed Hold (!) sent.".into();
                        }
                    }
                }

                while let Some(next_line) = job_queue.front() {
                    let needed = next_line.len() + 1;
                    if in_flight_bytes + needed <= GRBL_RX_BUFFER_LIMIT {
                        let line = job_queue.pop_front().unwrap();
                        let payload = format!("{line}\n");
                        if writer.write_all(payload.as_bytes()).is_err() {
                            stop_flag.store(true, Ordering::SeqCst);
                            break;
                        }
                        let _ = writer.flush();
                        in_flight_lens.push_back(needed);
                        in_flight_bytes += needed;

                        let mut t = telemetry.lock().unwrap();
                        t.lines_sent += 1;
                    } else {
                        break;
                    }
                }

                if last_poll.elapsed() >= Duration::from_millis(200) {
                    let _ = writer.write_all(b"?");
                    let _ = writer.flush();
                    last_poll = Instant::now();
                }

                line_buf.clear();
                match reader.read_line(&mut line_buf) {
                    Ok(0) => {}
                    Ok(_) => {
                        let resp = line_buf.trim();
                        if resp == "ok" || resp.starts_with("error:") {
                            if let Some(freed) = in_flight_lens.pop_front() {
                                in_flight_bytes = in_flight_bytes.saturating_sub(freed);
                            }
                            if resp.starts_with("error:") {
                                telemetry.lock().unwrap().last_message = resp.to_string();
                            }
                            if job_queue.is_empty() && in_flight_lens.is_empty() {
                                let mut t = telemetry.lock().unwrap();
                                if t.is_streaming {
                                    t.is_streaming = false;
                                    t.last_message = "Job complete!".into();
                                }
                            }
                        } else if resp.starts_with('<') && resp.ends_with('>') {
                            parse_grbl_status(resp, &telemetry);
                        } else if resp.starts_with("ALARM:") {
                            job_queue.clear();
                            in_flight_lens.clear();
                            in_flight_bytes = 0;
                            let mut t = telemetry.lock().unwrap();
                            t.is_streaming = false;
                            t.state = "ALARM".into();
                            t.last_message = resp.to_string();
                        } else if let Some(prb_body) = resp.strip_prefix("[PRB:") {
                            let clean = prb_body.trim_end_matches(']');
                            if let Some((coords_part, ok_flag)) = clean.split_once(':') {
                                if ok_flag.trim() == "1" {
                                    let mut vals = [0.0_f64; 3];
                                    for (idx, num_s) in coords_part.split(',').take(3).enumerate() {
                                        let p_res: Result<f64, _> = num_s.trim().parse();
                                        if let (Ok(v), Some(slot)) = (p_res, vals.get_mut(idx)) {
                                            *slot = v;
                                        }
                                    }
                                    let mut t = telemetry.lock().unwrap();
                                    // Convert MPos probe coordinate to WPos using WCO
                                    let wx = vals[0] - t.wco[0];
                                    let wy = vals[1] - t.wco[1];
                                    let wz = vals[2] - t.wco[2];
                                    t.probe_points.push([wx, wy, wz]);
                                    t.last_message = format!(
                                        "Probed #{}: X{:.2} Y{:.2} Z{:.3}",
                                        t.probe_points.len(),
                                        wx,
                                        wy,
                                        wz
                                    );
                                }
                            }
                        } else if !resp.is_empty() {
                            telemetry.lock().unwrap().last_message = resp.to_string();
                        }
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::TimedOut => {}
                    Err(e) => {
                        let mut t = telemetry.lock().unwrap();
                        t.last_message = format!("Serial read error: {e}");
                        stop_flag.store(true, Ordering::SeqCst);
                    }
                }
            }

            let mut t = telemetry.lock().unwrap();
            t.connected = false;
            t.is_streaming = false;
            t.state = "Disconnected".into();
        });
    }

    pub fn disconnect(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(SenderCmd::Disconnect);
        }
    }

    pub fn send_line(&self, line: impl Into<String>) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(SenderCmd::SendLine(line.into()));
        }
    }

    pub fn send_realtime(&self, byte: u8) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(SenderCmd::RealtimeByte(byte));
        }
    }

    pub fn jog(&self, axis: char, dist: f64, feed: f64) {
        self.send_line(format!("$J=G91 G21 {axis}{dist:.3} F{feed:.0}"));
    }

    pub fn start_gcode_job(&self, gcode: &str) {
        if let Some(tx) = &self.cmd_tx {
            let lines: Vec<String> = gcode.lines().map(|s| s.to_string()).collect();
            let _ = tx.send(SenderCmd::StartJob(lines));
        }
    }

    pub fn stop_job(&self) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(SenderCmd::StopJob);
        }
    }
    pub fn clear_probe_points(&self) {
        self.telemetry.lock().unwrap().probe_points.clear();
    }
}

fn parse_grbl_status(status: &str, telemetry: &Arc<Mutex<MachineTelemetry>>) {
    let inner = status.trim_start_matches('<').trim_end_matches('>');
    let mut parts = inner.split('|');
    let Some(state_str) = parts.next() else {
        return;
    };

    let mut t = telemetry.lock().unwrap();
    t.state = state_str.to_string();

    for field in parts {
        if let Some(coords_str) = field.strip_prefix("WCO:") {
            parse_coords(coords_str, &mut t.wco);
        } else if let Some(coords_str) = field.strip_prefix("MPos:") {
            parse_coords(coords_str, &mut t.mpos);
            for i in 0..4 {
                let m = t.mpos.get(i).copied().unwrap_or(0.0);
                let o = t.wco.get(i).copied().unwrap_or(0.0);
                if let Some(w) = t.wpos.get_mut(i) {
                    *w = m - o;
                }
            }
        } else if let Some(coords_str) = field.strip_prefix("WPos:") {
            parse_coords(coords_str, &mut t.wpos);
        }
    }
}

fn parse_coords(csv: &str, out: &mut [f64; 4]) {
    for (idx, val_str) in csv.split(',').take(4).enumerate() {
        if let (Ok(v), Some(slot)) = (val_str.parse::<f64>(), out.get_mut(idx)) {
            *slot = v;
        }
    }
}
