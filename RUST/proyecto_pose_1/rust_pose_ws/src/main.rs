use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::{accept_async, tungstenite::Message};

#[derive(Debug, Deserialize)]
struct PoseFrame {
    event: String,
    source: String,
    frame_id: u64,
    ts_ms: u64,
    image_width: u32,
    image_height: u32,
    people: Vec<Person>,
}

#[derive(Debug, Deserialize)]
struct Person {
    id: u32,
    right_elbow_deg: Option<f32>,
    keypoints: Vec<Keypoint>,
}

#[derive(Debug, Deserialize, Clone)]
struct Keypoint {
    idx: u8,
    x: f32,
    y: f32,
    score: Option<f32>,
}

#[derive(Debug, Serialize)]
struct Ack {
    event: &'static str,
    frame_id: u64,
    received_ts_ms: u64,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let addr = std::env::var("POSE_WS_ADDR").unwrap_or_else(|_| "127.0.0.1:9001".to_string());
    let listener = TcpListener::bind(&addr).await?;

    println!("Rust Pose WS server listening on ws://{}", addr);

    loop {
        let (stream, socket_addr) = listener.accept().await?;
        tokio::spawn(async move {
            if let Err(err) = handle_connection(stream, socket_addr).await {
                eprintln!("Connection error ({socket_addr}): {err}");
            }
        });
    }
}

async fn handle_connection(stream: TcpStream, socket_addr: std::net::SocketAddr) -> anyhow::Result<()> {
    let mut ws_stream = accept_async(stream).await?;
    println!("Client connected: {socket_addr}");

    while let Some(msg) = ws_stream.next().await {
        let msg = msg?;

        match msg {
            Message::Text(text) => match serde_json::from_str::<PoseFrame>(&text) {
                Ok(frame) => {
                    log_frame(&frame, socket_addr);

                    let ack = Ack {
                        event: "ack",
                        frame_id: frame.frame_id,
                        received_ts_ms: now_ms(),
                    };

                    let ack_text = serde_json::to_string(&ack)?;
                    ws_stream.send(Message::Text(ack_text)).await?;
                }
                Err(err) => {
                    let preview: String = text.chars().take(160).collect();
                    eprintln!(
                        "Invalid JSON from {socket_addr}: {err}. Payload preview: {preview}"
                    );
                }
            },
            Message::Close(_) => {
                println!("Client disconnected: {socket_addr}");
                break;
            }
            Message::Ping(payload) => {
                ws_stream.send(Message::Pong(payload)).await?;
            }
            Message::Binary(_) | Message::Pong(_) | Message::Frame(_) => {}
        }
    }

    Ok(())
}

fn log_frame(frame: &PoseFrame, socket_addr: std::net::SocketAddr) {
    let person_count = frame.people.len();

    if person_count == 0 {
        println!(
            "[{socket_addr}] event={} frame={} source={} ts={} size={}x{} people=0",
            frame.event,
            frame.frame_id,
            frame.source,
            frame.ts_ms,
            frame.image_width,
            frame.image_height
        );
        return;
    }

    let first = &frame.people[0];
    let angle_from_python = first.right_elbow_deg;
    let angle_from_rust = compute_right_elbow_deg(&first.keypoints);

    println!(
        "[{socket_addr}] event={} frame={} person_id={} people={} right_elbow_py={:?} right_elbow_rust={:?}",
        frame.event,
        frame.frame_id,
        first.id,
        person_count,
        angle_from_python,
        angle_from_rust
    );
}

fn compute_right_elbow_deg(keypoints: &[Keypoint]) -> Option<f32> {
    let mut by_idx: HashMap<u8, Keypoint> = HashMap::new();
    for kp in keypoints {
        by_idx.insert(kp.idx, kp.clone());
    }

    let shoulder = by_idx.get(&6)?;
    let elbow = by_idx.get(&8)?;
    let wrist = by_idx.get(&10)?;

    if shoulder.score.unwrap_or(1.0) <= 0.0
        || elbow.score.unwrap_or(1.0) <= 0.0
        || wrist.score.unwrap_or(1.0) <= 0.0
    {
        return None;
    }

    angle_deg(
        (shoulder.x, shoulder.y),
        (elbow.x, elbow.y),
        (wrist.x, wrist.y),
    )
}

fn angle_deg(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> Option<f32> {
    let ba = (a.0 - b.0, a.1 - b.1);
    let bc = (c.0 - b.0, c.1 - b.1);

    let norm_ba = (ba.0 * ba.0 + ba.1 * ba.1).sqrt();
    let norm_bc = (bc.0 * bc.0 + bc.1 * bc.1).sqrt();

    if norm_ba == 0.0 || norm_bc == 0.0 {
        return None;
    }

    let mut cos_angle = (ba.0 * bc.0 + ba.1 * bc.1) / (norm_ba * norm_bc);
    cos_angle = cos_angle.clamp(-1.0, 1.0);

    Some(cos_angle.acos().to_degrees())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
