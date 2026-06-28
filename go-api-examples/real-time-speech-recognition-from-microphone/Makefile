# Makefile for real-time-speech-recognition-from-microphone
#
# Simplifies the workflow around main.go, which implements:
#   - native hotwords (Contextual Biasing) for OOV term biasing
#   - post-processing OOV corrector fed by --correction-dict
#
# Usage:
#   make help                show this help
#   make build               compile the binary
#   make run                 build (if needed) and run the recognizer
#   make test                run the Go unit tests
#   make tidy                run `go mod tidy`
#   make clean               remove build artifacts and downloaded archives
#
# All paths can be overridden on the command line, e.g.:
#   make run MODEL_DIR=./my-models HOTWORDS=./terms.txt
#   make run USE_INT8=1
#   make build GOFLAGS=-v
#
# Cross-platform: works on Linux and macOS with stock GNU Make (>= 3.81).

# ---- Toolchain -------------------------------------------------------------

GO            ?= go
MAKE          ?= make
RM            ?= rm -f
CGO_ENABLED   ?= 1

# ---- Project layout --------------------------------------------------------

BIN_NAME      := real-time-speech-recognition-from-microphone
BIN           := ./$(BIN_NAME)
PKG           := .
GOFLAGS       ?=
LDFLAGS       ?=

# Model directory: the run.sh default uses the WenetSpeech model.
MODEL_DIR     ?= ./icefall-asr-zipformer-streaming-wenetspeech-20230615
MODEL_TYPE    ?= zipformer2

# Use int8 quantized model files when set to 1 (smaller, slightly less accurate).
USE_INT8      ?= 0

# ---- OOV configuration -----------------------------------------------------

HOTWORDS      ?= ./hotwords.txt
# 2.0 (up from 1.5) is needed to beat frequent homophone substitutions
# such as 哀凤 / 爱风 / 哀风 for "iPhone". Pushing higher than ~2.5
# tends to over-fire the hotword when the speaker did not actually
# say it, so 2.0 is the sweet spot for this corpus.
HOTWORDS_SCORE ?= 2.0
CORRECTION    ?= ./correction-dict.txt

# EXTRA_HOTWORDS is a user-specific term file (e.g. ./my-terms.txt)
# that is merged into HOTWORDS at startup. Leave empty to skip.
EXTRA_HOTWORDS ?= ./my-terms.txt

# ---- Derived model paths ---------------------------------------------------

# Suffix toggles between int8 and full precision model files.
INT8_SUFFIX   := $(if $(filter 1,$(USE_INT8)),.int8,)
ENCODER       := $(MODEL_DIR)/exp/encoder-epoch-12-avg-4-chunk-16-left-128$(INT8_SUFFIX).onnx
DECODER       := $(MODEL_DIR)/exp/decoder-epoch-12-avg-4-chunk-16-left-128$(INT8_SUFFIX).onnx
JOINER        := $(MODEL_DIR)/exp/joiner-epoch-12-avg-4-chunk-16-left-128$(INT8_SUFFIX).onnx
TOKENS        := $(MODEL_DIR)/data/lang_char/tokens.txt

# Sources include main.go and the OOV corrector package.
SOURCES       := main.go oov_corrector.go
EXTRA_GO_FILES := oov_corrector_test.go

# ---- Default target --------------------------------------------------------

.DEFAULT_GOAL := help

# `run` depends on `build` so a stale binary is rebuilt automatically.
.PHONY: all build run test tidy clean help check-models

# `all` is an alias for `build`.
all: build

# ---- Targets ---------------------------------------------------------------

# `build` compiles the project and produces the executable.
build: $(BIN)

# `run` depends on build so it always runs the latest source.
run: build check-models
	@echo ">> Starting $(BIN_NAME)..."
	$(BIN) \
	  --encoder   $(ENCODER) \
	  --decoder   $(DECODER) \
	  --joiner    $(JOINER) \
	  --tokens    $(TOKENS) \
	  --model-type $(MODEL_TYPE) \
	  --hotwords-file $(HOTWORDS) \
	  --hotwords-score $(HOTWORDS_SCORE) \
	  $(if $(EXTRA_HOTWORDS),--extra-hotwords-file $(EXTRA_HOTWORDS),) \
	  --correction-dict $(CORRECTION)

# `test` runs the Go unit tests, including the OOV accuracy tests.
test:
	@echo ">> Running Go unit tests..."
	$(GO) test -v $(PKG)

# `tidy` updates go.mod / go.sum.
tidy:
	@echo ">> Running go mod tidy..."
	$(GO) mod tidy

# `clean` removes the binary and downloaded archives.
clean:
	@echo ">> Cleaning build artifacts..."
	$(RM) $(BIN)
	$(RM) *.tar.bz2

# `help` documents every target and the overrideable variables.
help:
	@echo "real-time-speech-recognition-from-microphone - Makefile help"
	@echo ""
	@echo "Targets:"
	@echo "  build      Compile the project and produce the binary"
	@echo "  run        Build (if needed) and run the recognizer with hotwords + OOV correction"
	@echo "  test       Run the Go unit tests (including OOV accuracy tests)"
	@echo "  tidy       Run 'go mod tidy' to refresh module dependencies"
	@echo "  clean      Remove the compiled binary and any downloaded archives"
	@echo "  help       Show this help message"
	@echo "  all        Alias for 'build'"
	@echo ""
	@echo "Overrideable variables (use VAR=value on the command line):"
	@echo "  GO              Go toolchain binary (default: go)"
	@echo "  CGO_ENABLED     Whether cgo is enabled (default: 1; required for malgo/sherpa-onnx)"
	@echo "  GOFLAGS         Extra flags passed to 'go build' (default: empty)"
	@echo "  LDFLAGS         Extra linker flags passed to 'go build' (default: empty)"
	@echo "  MODEL_DIR       Path to the model directory (default: ./icefall-asr-zipformer-streaming-wenetspeech-20230615)"
	@echo "  MODEL_TYPE      Model type hint passed to the recognizer (default: zipformer2)"
	@echo "  USE_INT8        Use int8 quantized model files if 1, else full precision (default: 0)"
	@echo "  HOTWORDS        Path to the hotwords file (default: ./hotwords.txt)"
	@echo "  EXTRA_HOTWORDS  Optional user term file merged into HOTWORDS (default: ./my-terms.txt; set to '' to disable)"
	@echo "  HOTWORDS_SCORE  Hotwords bias score, typically 1.2..2.5 (default: 2.0)"
	@echo "  CORRECTION      Path to the OOV correction dictionary (default: ./correction-dict.txt)"
	@echo ""
	@echo "Examples:"
	@echo "  make build"
	@echo "  make run"
	@echo "  make run USE_INT8=1"
	@echo "  make run MODEL_DIR=./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20 MODEL_TYPE=zipformer"
	@echo "  make run HOTWORDS=./my-terms.txt HOTWORDS_SCORE=1.8"
	@echo "  make clean && make build GOFLAGS=-v"

# ---- Rules -----------------------------------------------------------------

# Link rule: produces the binary from main.go and oov_corrector.go.
# Depends on the source files plus go.mod / go.sum so module changes
# trigger a rebuild.
$(BIN): $(SOURCES) $(EXTRA_GO_FILES) go.mod go.sum
	@echo ">> Building $(BIN_NAME)..."
	CGO_ENABLED=$(CGO_ENABLED) $(GO) build $(GOFLAGS) -ldflags '$(LDFLAGS)' -o $(BIN) $(PKG)
	@echo ">> Built $(BIN)"

# `check-models` is a guard target: it fails fast with a clear error if the
# required model files are missing, instead of letting the recognizer crash
# with a less obvious error inside the C runtime.
check-models:
	@for f in $(ENCODER) $(DECODER) $(JOINER) $(TOKENS); do \
	  if [ ! -f $$f ]; then \
	    echo "ERROR: required model file missing: $$f" >&2; \
	    echo "       Set MODEL_DIR=... or run ./run.sh first to download models." >&2; \
	    exit 1; \
	  fi; \
	done
	@if [ ! -f $(HOTWORDS) ]; then \
	  echo "WARN: hotwords file $(HOTWORDS) not found; recognizer will run without Contextual Biasing" >&2; \
	fi
	@if [ ! -f $(CORRECTION) ]; then \
	  echo "WARN: correction dictionary $(CORRECTION) not found; post-processing will be a no-op" >&2; \
	fi


# alias
h: help
r : run
t: test
cl: clean
ck: check-models
td: tidy
bd: build