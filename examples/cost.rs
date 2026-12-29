//! Time per second of audio, classic against robust, with three takes of one word.
use rustpotter::*;
fn main() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/resources/");
    let takes: Vec<String> = (1..=3)
        .map(|i| format!("{dir}oye_casa_g_{i}.wav"))
        .collect();
    let audio: Vec<Vec<f32>> = takes
        .iter()
        .map(|p| {
            let mut r = hound::WavReader::open(p).unwrap();
            let step = r.spec().sample_rate as usize / 16000;
            let scale = (1i64 << (r.spec().bits_per_sample - 1)) as f32;
            let stride = step.max(1) * r.spec().channels as usize;
            r.samples::<i32>()
                .step_by(stride)
                .map(|s| s.unwrap() as f32 / scale)
                .collect()
        })
        .collect();
    let classic =
        WakewordRef::new_from_sample_files("w".into(), None, None, takes.clone(), 16).unwrap();
    let robust = WakewordRef::new_robust("w".into(), None, &audio).unwrap();
    for (name, reference) in [("classic", classic), ("robust", robust)] {
        let mut config = RustpotterConfig::default();
        config.fmt.sample_rate = 16000;
        config.fmt.channels = 1;
        config.fmt.sample_format = SampleFormat::F32;
        config.detector.avg_threshold = 0.;
        let mut detector = Rustpotter::new(&config).unwrap();
        detector.add_wakeword_ref("w", reference).unwrap();
        let live: Vec<f32> = audio
            .concat()
            .into_iter()
            .cycle()
            .take(16000 * 60)
            .collect();
        let start = std::time::Instant::now();
        for frame in live.chunks_exact(480) {
            detector.process_samples(frame.to_vec());
        }
        println!(
            "{name}: {:.2} ms per second of audio",
            start.elapsed().as_secs_f32() * 1000. / 60.
        );
    }
}
