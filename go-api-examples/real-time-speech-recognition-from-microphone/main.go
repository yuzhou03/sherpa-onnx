package main

import (
	"fmt"
	"github.com/gen2brain/malgo"
	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
	flag "github.com/spf13/pflag"
	"log"
	"os"
	"strings"
)

// initRecognizer builds the OnlineRecognizer from command-line flags.
//
// It implements both OOV countermeasures described in gs.md:
//   - Solution 1 (hotwords): registers --hotwords-file / --hotwords-score
//     with the native sherpa-onnx Contextual Biasing mechanism so the
//     decoder is biased toward domain terms during search.
//   - Solution 2 (post-processing): wired up in main() via the
//     OOVCorrector loaded from --correction-dict.
//
// The hotwords layer reduces OOV errors at the source; the post-
// processing layer fixes whatever still leaks through. Together they
// keep the recognizer usable for vertical-domain terminology such as
// "WSL2", "PortAudio" or "Ubuntu" without touching tokens.txt.
func initRecognizer() *sherpa.OnlineRecognizer {
	config := sherpa.OnlineRecognizerConfig{}
	config.FeatConfig = sherpa.FeatureConfig{SampleRate: 16000, FeatureDim: 80}

	flag.StringVar(&config.ModelConfig.Transducer.Encoder, "encoder", "", "Path to the transducer encoder model")
	flag.StringVar(&config.ModelConfig.Transducer.Decoder, "decoder", "", "Path to the transducer decoder model")
	flag.StringVar(&config.ModelConfig.Transducer.Joiner, "joiner", "", "Path to the transducer joiner model")
	flag.StringVar(&config.ModelConfig.Paraformer.Encoder, "paraformer-encoder", "", "Path to the paraformer encoder model")
	flag.StringVar(&config.ModelConfig.Paraformer.Decoder, "paraformer-decoder", "", "Path to the paraformer decoder model")
	flag.StringVar(&config.ModelConfig.Tokens, "tokens", "", "Path to the tokens file")
	flag.IntVar(&config.ModelConfig.NumThreads, "num-threads", 1, "Number of threads for computing")
	flag.IntVar(&config.ModelConfig.Debug, "debug", 0, "Whether to show debug message")
	flag.StringVar(&config.ModelConfig.ModelType, "model-type", "", "Optional. Used for loading the model in a faster way")
	flag.StringVar(&config.ModelConfig.Provider, "provider", "cpu", "Provider to use")
	flag.StringVar(&config.DecodingMethod, "decoding-method", "greedy_search", "Decoding method. Possible values: greedy_search, modified_beam_search")
	flag.IntVar(&config.MaxActivePaths, "max-active-paths", 4, "Used only when --decoding-method is modified_beam_search")
	flag.IntVar(&config.EnableEndpoint, "enable-endpoint", 1, "Whether to enable endpoint")
	flag.Float32Var(&config.Rule1MinTrailingSilence, "rule1-min-trailing-silence", 2.4, "Threshold for rule1")
	flag.Float32Var(&config.Rule2MinTrailingSilence, "rule2-min-trailing-silence", 1.2, "Threshold for rule2")
	flag.Float32Var(&config.Rule3MinUtteranceLength, "rule3-min-utterance-length", 20, "Threshold for rule3")

	// --- Solution 1: native hotwords (Contextual Biasing) ---
	// Hotwords bias the decoder toward listed terms. Score typically
	// sits in [1.2, 2.0]; too high forces the model onto the hotword
	// even when the speaker said something else.
	flag.StringVar(&config.HotwordsFile, "hotwords-file", "", "Path to a hotwords file (one term per line) for Contextual Biasing")
	flag.Float32Var(&config.HotwordsScore, "hotwords-score", 1.5, "Bias score for hotwords, typically 1.2..2.0")

	flag.Parse()

	if config.HotwordsFile != "" {
		// Fail fast: a missing hotwords file is almost always a typo,
		// and silently degrading to no-hotwords mode hides the mistake.
		if _, err := os.Stat(config.HotwordsFile); err != nil {
			log.Fatalf("hotwords file not accessible: %v", err)
		}
		log.Printf("Using hotwords file=%s score=%g", config.HotwordsFile, config.HotwordsScore)
	} else {
		log.Println("No hotwords file provided; relying on post-processing only")
	}

	log.Println("Initializing recognizer (may take several seconds)")
	recognizer := sherpa.NewOnlineRecognizer(&config)
	log.Println("Recognizer created!")
	return recognizer
}

func main() {
	ctx, err := malgo.InitContext(nil, malgo.ContextConfig{}, func(message string) {
		fmt.Printf("LOG <%v>", message)
	})
	chk(err)

	defer func() {
		_ = ctx.Uninit()
		ctx.Free()
	}()

	deviceConfig := malgo.DefaultDeviceConfig(malgo.Duplex)
	deviceConfig.Capture.Format = malgo.FormatS16
	deviceConfig.Capture.Channels = 1
	deviceConfig.Playback.Format = malgo.FormatS16
	deviceConfig.Playback.Channels = 1
	deviceConfig.SampleRate = 16000
	deviceConfig.Alsa.NoMMap = 1

	// Register the correction-dict flag BEFORE initRecognizer, because
	// initRecognizer calls flag.Parse() and we want this flag parsed in
	// the same pass.
	correctionDictPath := flag.String("correction-dict", "", "Path to an OOV correction dictionary (format: wrong=>correct, one per line)")

	recognizer := initRecognizer()
	defer sherpa.DeleteOnlineRecognizer(recognizer)

	stream := sherpa.NewOnlineStream(recognizer)
	defer sherpa.DeleteOnlineStream(stream)

	// --- Solution 2: post-processing OOV corrector ---
	// Loaded after the recognizer so a bad dict path never prevents the
	// model from starting. An empty path yields a no-op corrector.
	corrector, err := NewOOVCorrector(*correctionDictPath)
	if err != nil {
		log.Fatalf("init OOV corrector: %v", err)
	}
	if corrector.Size() > 0 {
		log.Printf("OOV corrector active with %d entries", corrector.Size())
	} else {
		log.Println("OOV corrector disabled (empty dictionary)")
	}

	var last_text string

	segment_idx := 0

	onRecvFrames := func(_, pSample []byte, framecount uint32) {
		samples := samplesInt16ToFloat(pSample)
		stream.AcceptWaveform(16000, samples)

		// Please use a separate goroutine for decoding in your app
		for recognizer.IsReady(stream) {
			recognizer.Decode(stream)
		}
		rawText := recognizer.GetResult(stream).Text
		// Apply post-processing correction (Solution 2). This is the
		// safety net for OOV terms that survived the hotwords layer.
		text := corrector.Correct(rawText)

		if len(text) != 0 && last_text != text {
			last_text = strings.ToLower(text)
			fmt.Printf("\r%d: %s", segment_idx, last_text)
		}

		if recognizer.IsEndpoint(stream) {
			if len(text) != 0 {
				segment_idx++
				fmt.Println()
			}
			recognizer.Reset(stream)
		}
	}

	captureCallbacks := malgo.DeviceCallbacks{
		Data: onRecvFrames,
	}

	device, err := malgo.InitDevice(ctx.Context, deviceConfig, captureCallbacks)
	chk(err)

	err = device.Start()
	chk(err)
	fmt.Println("Started. Please speak. Press ctrl + C  to exit")
	fmt.Scanln()
	device.Uninit()

	// Print a final correction report so users can see how much the
	// post-processing layer actually helped during this session.
	stats := corrector.Stats()
	log.Printf("OOV correction stats: processed=%d corrected=%d", stats.TotalProcessed, stats.TotalCorrected)
}

func chk(err error) {
	if err != nil {
		panic(err)
	}
}

func samplesInt16ToFloat(inSamples []byte) []float32 {
	numSamples := len(inSamples) / 2
	outSamples := make([]float32, numSamples)

	for i := 0; i != numSamples; i++ {
		// Decode two bytes into an int16 using bit manipulation
		s16 := int16(inSamples[2*i]) | int16(inSamples[2*i+1])<<8
		outSamples[i] = float32(s16) / 32768
	}

	return outSamples
}
