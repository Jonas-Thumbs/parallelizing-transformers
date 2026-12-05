# Parallel FlashAttention with OpenMP (variants: simple, simd, splitkv)
#
#   make            build
#   make run        small run, prints the matrices and checks against naive attention
#   make check      correctness test of every variant and several thread counts
#   make benchmark  time every variant with the settings below
#   make scaling    time VARIANT for each thread count in THREADS_LIST
#
# Variables can be set on the command line, e.g. make scaling VARIANT=splitkv N=4096

CC = gcc
CFLAGS = -O3 -std=c11 -Wall -Wextra -fopenmp
LDLIBS = -lm
TARGET = parallel_flash_attention

N = 2048
D = 256
BQ = 32
BK = 64
VARIANT = simd
# 0 = OpenMP default (OMP_NUM_THREADS, else all CPUs)
THREADS = 0
# 0 = choose automatically (splitkv only)
SPLITS = 0
REPEAT = 5
THREADS_LIST = 1 2 4 8

OPTS = --bq $(BQ) --bk $(BK) --splits $(SPLITS) --repeat $(REPEAT) --quiet

.PHONY: all run check benchmark scaling clean

all: $(TARGET)

$(TARGET): $(TARGET).c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

run: $(TARGET)
	./$(TARGET) 10 5 --bq 4 --bk 3 --variant $(VARIANT) --check

check: $(TARGET)
	@for v in simple simd splitkv; do for t in 1 3 8; do for sp in 0 3; do \
	for nd in "10 5" "257 33"; do \
		./$(TARGET) $$nd --bq 8 --bk 16 --variant $$v --threads $$t --splits $$sp \
			--quiet --check > /dev/null \
			|| { echo "FAILED: $$v threads=$$t splits=$$sp N,d=$$nd"; exit 1; }; \
	done; done; done; done; echo "all checks passed"

benchmark: $(TARGET)
	@for v in simple simd splitkv; do \
		./$(TARGET) $(N) $(D) --variant $$v --threads $(THREADS) $(OPTS); \
	done

scaling: $(TARGET)
	@for t in $(THREADS_LIST); do \
		./$(TARGET) $(N) $(D) --variant $(VARIANT) --threads $$t $(OPTS); \
	done

clean:
	rm -f $(TARGET)
