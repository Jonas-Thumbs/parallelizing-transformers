CC = gcc
CFLAGS = -O3 -g -std=c11 -Wall -Wextra -fopenmp
# optional: make ARCH=-march=native (wider SIMD; also rebuild the other versions for a fair comparison)
ARCH =
LDLIBS = -lm

TARGET = parallel_flash_attention

# problem size and tiles (same defaults as the other implementations)
N = 2048
D = 256
BQ = 32
BK = 64

# parallel settings
VARIANT = simd
# 0 = OpenMP default (OMP_NUM_THREADS, else all logical CPUs)
THREADS = 0
# 0 = choose the number of key/value splits automatically (splitkv only)
SPLITS = 0
REPEAT = 5

# lists for the sweeps
VARIANTS = simd splitkv
THREADS_LIST = 1 2 4 8
BQ_LIST = 8 16 32 64 128 256

# cachegrind is ~50x slower, so it uses a smaller problem by default
CG_N = 1024
CG_D = 64
CG_THREADS = 4

# hardware events for perf stat (user space only, allowed with perf_event_paranoid <= 2)
PERF_EVENTS = cache-references:u,cache-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,LLC-loads:u,LLC-load-misses:u

ARGS = $(N) $(D) --bq $(BQ) --bk $(BK) --variant $(VARIANT) \
       --threads $(THREADS) --splits $(SPLITS) --repeat $(REPEAT)

SEQ_DIR = ../sequential-flash-attention

.PHONY: all run check benchmark variants tiles scaling counters perf \
        cachegrind cachegrind-compare clean

all: $(TARGET)

$(TARGET): $(TARGET).c
	$(CC) $(CFLAGS) $(ARCH) $< -o $@ $(LDLIBS)

run: $(TARGET)
	./$(TARGET) 10 5 --bq 4 --bk 3 --variant $(VARIANT) --threads $(THREADS) --check

check: $(TARGET)
	@fail=0; \
	for v in $(VARIANTS); do for t in 1 3 8; do for sp in 0 3; do \
	for nd in "10 5" "257 33" "1000 64"; do \
		./$(TARGET) $$nd --bq $(BQ) --bk $(BK) --variant $$v --threads $$t --splits $$sp \
			--quiet --check > /dev/null || { echo "FAILED: $$v threads=$$t splits=$$sp N,d=$$nd"; fail=1; }; \
	done; done; done; done; \
	if [ $$fail -eq 0 ]; then echo "all checks passed"; else exit 1; fi

benchmark: $(TARGET)
	./$(TARGET) $(ARGS) --quiet

variants: $(TARGET)
	@for v in $(VARIANTS); do \
		./$(TARGET) $(N) $(D) --bq $(BQ) --bk $(BK) --variant $$v \
			--threads $(THREADS) --splits $(SPLITS) --repeat $(REPEAT) --quiet; \
	done

tiles: $(TARGET)
	@for bq in $(BQ_LIST); do \
		./$(TARGET) $(N) $(D) --bq $$bq --bk $(BK) --variant $(VARIANT) \
			--threads $(THREADS) --splits $(SPLITS) --repeat $(REPEAT) --quiet; \
	done

scaling: $(TARGET)
	@$(MAKE) --no-print-directory -C $(SEQ_DIR) sequential_flash_attention > /dev/null
	@echo "sequential baseline:"; $(SEQ_DIR)/sequential_flash_attention $(N) $(D) --bq $(BQ) --bk $(BK) --quiet
	@for t in $(THREADS_LIST); do \
		./$(TARGET) $(N) $(D) --bq $(BQ) --bk $(BK) --variant $(VARIANT) \
			--threads $$t --splits $(SPLITS) --repeat $(REPEAT) --quiet; \
	done

counters: $(TARGET)
	./$(TARGET) $(ARGS) --quiet --counters

perf: $(TARGET)
	perf stat -e $(PERF_EVENTS) ./$(TARGET) $(ARGS) --quiet

# --instr-at-start=no + the CACHEGRIND_START/STOP_INSTRUMENTATION markers in the code:
# only the kernel is simulated. Valgrind runs the threads one at a time on one simulated
# cache hierarchy, so the counts show the total memory traffic of the access pattern,
# not per-core cache behaviour. The per-function breakdown is in cachegrind.out.<variant>.
cachegrind: $(TARGET)
	OMP_WAIT_POLICY=passive valgrind --tool=cachegrind --cache-sim=yes --instr-at-start=no \
		--cachegrind-out-file=cachegrind.out.$(VARIANT) \
		./$(TARGET) $(CG_N) $(CG_D) --bq $(BQ) --bk $(BK) --variant $(VARIANT) \
		--threads $(CG_THREADS) --splits $(SPLITS) --quiet
	cg_annotate cachegrind.out.$(VARIANT) | sed -n "/Function:file summary/,/^-- Function:file\|Annotated source/p" | head -30

cachegrind-compare: $(TARGET)
	@for v in $(VARIANTS); do \
		echo "== variant=$$v N=$(CG_N) d=$(CG_D) Bq=$(BQ) Bk=$(BK) threads=$(CG_THREADS)"; \
		OMP_WAIT_POLICY=passive valgrind --tool=cachegrind --cache-sim=yes --instr-at-start=no \
			--cachegrind-out-file=/dev/null \
			./$(TARGET) $(CG_N) $(CG_D) --bq $(BQ) --bk $(BK) --variant $$v \
			--threads $(CG_THREADS) --splits $(SPLITS) --quiet 2>&1 \
			| grep -E "D refs|D1  misses|LLd misses|D1  miss rate|LLd miss rate" | sed 's/^==[0-9]*== /   /'; \
	done

clean:
	rm -f $(TARGET) cachegrind.out.*
