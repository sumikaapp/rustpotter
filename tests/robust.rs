use rustpotter::{
    Rustpotter, RustpotterConfig, SampleFormat, WakewordLoad, WakewordRef, WakewordSave,
    FEATURES_CLASSIC, FEATURES_ROBUST,
};

fn read(name: &str) -> Vec<f32> {
    let path = format!("{}/tests/resources/{name}", env!("CARGO_MANIFEST_DIR"));
    let mut reader = hound::WavReader::open(path).unwrap();
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => reader
            .samples::<i32>()
            .map(|s| s.unwrap() as f32 / (1i64 << (spec.bits_per_sample - 1)) as f32)
            .collect(),
    };
    let mono: Vec<f32> = samples
        .iter()
        .step_by(spec.channels as usize)
        .copied()
        .collect();
    // Nearest sample is enough for a test.
    let step = spec.sample_rate as f32 / 16000.;
    (0..(mono.len() as f32 / step) as usize)
        .map(|i| mono[(i as f32 * step) as usize])
        .collect()
}

fn detector(reference: WakewordRef, threshold: f32) -> Rustpotter {
    let mut config = RustpotterConfig::default();
    config.fmt.sample_rate = 16000;
    config.fmt.channels = 1;
    config.fmt.sample_format = SampleFormat::F32;
    config.detector.threshold = threshold;
    config.detector.min_scores = 3;
    let mut detector = Rustpotter::new(&config).unwrap();
    detector.add_wakeword_ref("w", reference).unwrap();
    detector
}

fn best_score(reference: WakewordRef, audio: &[f32]) -> f32 {
    let mut detector = detector(reference, 0.01);
    let padded: Vec<f32> = [vec![0.; 16000], audio.to_vec(), vec![0.; 16000]].concat();
    let mut best = 0f32;
    for frame in padded.chunks_exact(detector.get_samples_per_frame()) {
        let done = detector.process_samples(frame.to_vec()).map(|d| d.score);
        let partial = detector.get_partial_detection().map(|d| d.score);
        best = best.max(done.or(partial).unwrap_or(0.));
    }
    best
}

fn takes(skip: usize) -> Vec<Vec<f32>> {
    (1..=5)
        .filter(|i| *i != skip)
        .map(|i| read(&format!("oye_casa_g_{i}.wav")))
        .collect()
}

#[test]
fn every_held_out_take_scores_above_another_word() {
    for held in 1..=5 {
        let build = || WakewordRef::new_robust("oye casa".into(), None, &takes(held)).unwrap();
        let own = best_score(build(), &read(&format!("oye_casa_g_{held}.wav")));
        let other = ["alexa.wav", "alexa2.wav", "alexa3.wav"]
            .iter()
            .map(|f| best_score(build(), &read(f)))
            .fold(0., f32::max);
        assert!(own > other, "take {held}: {own} against {other}");
    }
}

#[test]
fn it_survives_a_save_and_load() {
    let audio = read("oye_casa_g_1.wav");
    let reference = WakewordRef::new_robust("oye casa".into(), None, &takes(1)).unwrap();
    let bytes = reference.save_to_buffer().unwrap();
    let loaded = WakewordRef::load_from_buffer(&bytes).unwrap();
    assert_eq!(loaded.features, FEATURES_ROBUST);
    assert_eq!(best_score(reference, &audio), best_score(loaded, &audio));
}

#[test]
fn files_of_3_0_2_are_classic_and_do_not_mix() {
    let path = format!(
        "{}/tests/resources/oye_casa_g.rpw",
        env!("CARGO_MANIFEST_DIR")
    );
    assert_eq!(
        WakewordRef::load_from_file(&path).unwrap().features,
        FEATURES_CLASSIC
    );
    let robust = WakewordRef::new_robust("oye casa".into(), None, &takes(1)).unwrap();
    let mut detector = detector(robust, 0.5);
    assert!(detector.add_wakeword_from_file("old", &path).is_err());
}

#[test]
fn it_refuses_recordings_without_sound() {
    assert!(WakewordRef::new_robust("x".into(), None, &[]).is_err());
    assert!(WakewordRef::new_robust("x".into(), None, &[vec![0.; 100]]).is_err());
    assert!(WakewordRef::new_robust("x".into(), None, &[vec![0.; 16000]]).is_err());
}
