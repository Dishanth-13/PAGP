# PAGP — Parallel Computing Laboratory
## Presentation Script

> **How to use this document**
> Each section is one slide (or one demo segment).
> * **On screen** is what the audience sees.
> * **Say** is the spoken script. Read it, or paraphrase it in your own words.
> * **Demo** marks the moments to switch to the live dashboard.
>
> Every number in this script was measured on our own machine (Windows 11, Intel Core i5-13450HX, NVIDIA RTX 3050 Laptop GPU 6 GB, on AC power) and is recorded in the project README.
>
> **Suggested length:** about 25 minutes of talk plus 5–10 minutes of live demo and questions.

---

## Running order at a glance

| # | Segment | Time |
|---|---|---|
| 1 | Opening: what PAGP is | 1.5 min |
| 2 | The question we wanted to answer | 1.5 min |
| 3 | Three execution models | 2 min |
| 4 | Hardware and toolchain | 1 min |
| 5 | System architecture | 2 min |
| 6 | Engineering principles: honest measurement | 2 min |
| 7 | Benchmark methodology (incl. the warm-up discovery) | 2.5 min |
| 8 | Workload 1: Matrix multiplication | 2 min |
| 9 | Workload 2: Reduction | 2 min |
| 10 | Workload 3: Histogram | 2 min |
| 11 | Workload 4: Sorting | 2 min |
| 12 | Workload 5: Monte Carlo π | 2 min |
| 13 | Big-picture lessons across all five | 2 min |
| 14 | Live demo: the dashboard | 5–7 min |
| 15 | Testing and verification | 1 min |
| 16 | Challenges we solved | 1.5 min |
| 17 | Limitations and future work | 1 min |
| 18 | Conclusion | 1 min |
| — | Q&A preparation | — |

---

## 1. Opening: what PAGP is

**On screen**
> **PAGP: Parallel Computing Laboratory**
> One computation, three ways: Sequential C++ · OpenMP · CUDA.
> Measured, validated, compared.

**Say**
> "Good morning. Our PAGP project is a **Parallel Computing Laboratory**: a platform that takes a computational problem and solves it three different ways.
> First, as an ordinary single-threaded C++ program. Second, in parallel on all the CPU cores using OpenMP. Third, on the graphics card using NVIDIA CUDA.
>
> It then measures how long each version takes, checks that every version produced the *correct* answer, and compares them: speedup, efficiency, throughput.
>
> We implemented **five classic parallel problems** and wrapped everything in an interactive dashboard, which we'll demo live.
> The most important thing about this project: **every number you'll see today comes from a real execution on real hardware.** Nothing is simulated or hard-coded."

---

## 2. The question we wanted to answer

**On screen**
> *Is the GPU always faster?*
> *How much do more CPU threads really help?*
> *Where does the time actually go?*

**Say**
> "The common belief is simple: *GPUs are fast, so put everything on the GPU.* We wanted to test that properly.
>
> When does parallelism pay off, and when does it not? How much faster do 16 threads really make a program? And when the GPU is fast, is it the *computation* that is fast, or does copying the data to the GPU eat the gain?
>
> The answer, as you'll see, is: **it depends on the problem.** Five different problems give five different answers, and the lab lets us show exactly why."

---

## 3. Three execution models

**On screen**

| Model | How it runs | Parallelism |
|---|---|---|
| Sequential CPU | 1 thread, C++17 | none: the **baseline** |
| OpenMP CPU | a team of threads sharing memory | split loops / data across cores |
| CUDA GPU | thousands of lightweight threads in blocks | data-parallel kernels on the GPU |

**Say**
> "Three execution models.
>
> **Sequential** is our reference point: one thread, one core. Every speedup is measured against it.
>
> **OpenMP** is shared-memory parallelism on the CPU. We annotate loops with directives like `#pragma omp parallel for`, and the work is divided among threads. Our CPU has 10 physical cores and 16 hardware threads.
> The art is avoiding *races*, where two threads write the same memory. We use private per-thread results and merge them at the end.
>
> **CUDA** runs on the GPU. Instead of 16 threads, we launch *tens of thousands*, organised into blocks. The GPU has its own memory, so data must be **copied over PCIe** before and after.
> GPU-specific tools: **shared memory** (a fast on-chip scratchpad per block), **warp shuffles** (threads exchanging registers directly), and **atomic operations** (safe concurrent updates)."

---

## 4. Hardware and toolchain

**On screen**
> * **CPU:** Intel Core i5-13450HX (6 performance + 4 efficiency cores, 16 threads)
> * **GPU:** NVIDIA GeForce RTX 3050 Laptop, 6 GB, compute capability 8.6 (`sm_86`), 20 SMs
> * **Toolchain:** MSVC 19.39 · CUDA 12.6 · OpenMP · CMake + Ninja
> * **Front end:** Python 3 · ctypes · NumPy · Streamlit · Plotly · pytest

**Say**
> "This is the machine every result comes from: a laptop. That matters, because laptops change their clock speeds with power and temperature, which we'll come back to.
> The engine is C++17 and CUDA, built with CMake. Everything above it is Python."

---

## 5. System architecture

**On screen**
```
 Streamlit dashboard (6 pages)        ← presentation
        │
 engine/ (Python): runner · metrics · ctypes bindings   ← orchestration
        │   stable C API (pcl_api.h)
 pcl_core.dll (C++/CUDA): timing · validation · algorithms   ← computation
        │
 Sequential C++ │ OpenMP │ CUDA kernels
```
> About 5,600 lines of C++/CUDA · 1,950 lines of Python engine · 2,150 lines of dashboard · 1,470 lines of tests

**Say**
> "The project is built in layers.
>
> At the bottom is **`pcl_core.dll`**, our native engine in C++ and CUDA. It contains all five algorithms in all their variants. It also does the **timing and the correctness checks itself**, so Python overhead never ends up in a measurement.
>
> The engine exposes a **plain C interface** (`pcl_api.h`) with simple structs and error codes. That boundary is deliberately stable: the Python side checks the struct sizes on load, so a mismatch can never silently corrupt results.
>
> Above it, the **Python engine** generates experiments and computes the derived metrics: speedup and efficiency.
>
> On top is the **Streamlit dashboard**. It contains no algorithm code; it only calls the engine."

---

## 6. Engineering principles: honest measurement

**On screen**
> 1. Every result is validated against an **independent** reference.
> 2. GPU time is reported **two ways**: kernel-only *and* end-to-end.
> 3. No silent fallbacks: if CUDA is unavailable, we say so.
> 4. Missing metrics show as "—", never as 0.
> 5. Deterministic inputs: the same seed gives identical data in every mode.

**Say**
> "Five rules guided every phase.
>
> **One:** a fast wrong answer is worthless, so every run is checked against a reference computed a *different way*. For example, a NumPy re-implementation, or a different sorting algorithm.
>
> **Two:** for the GPU we always show *two* times. Kernel time is the GPU computing. End-to-end time adds copying data to and from the GPU. Comparing CPU time against kernel-only time flatters the GPU, so our headline speedup uses end-to-end.
>
> **Three:** if there's no usable GPU, the CUDA options say *CUDA unavailable*. They never quietly run on the CPU and pretend.
>
> **Four:** if a metric doesn't exist, for example transfer time on the CPU, we show a dash, not a zero.
>
> **Five:** inputs come from counter-based random generators, so every implementation receives *exactly* the same data."

---

## 7. Benchmark methodology

**On screen**
> * **CPU:** `steady_clock` around the computation only
> * **GPU:** CUDA events, giving H2D │ kernel │ D2H │ end-to-end
> * **Repetitions:** report the **median**, plus min and std dev
> * **Warm-up:** at least 500 ms of GPU work before timing (our discovery)
> * **Speedup** S = T_seq / T_mode    **Efficiency** E = S / threads
>
> | GPU warm-up before timing (10⁸ Monte Carlo samples) | Median kernel time |
> |---|---|
> | 0 runs | 17.1 ms |
> | 2 runs | 9.0 ms |
> | 20 runs | 2.9 ms |
> | ≥ 500 ms of work | **1.71 ms** |

**Say**
> "How we measure. CPU code is timed with a high-resolution clock around just the computation. GPU code is timed with CUDA events, which split each run into upload, kernel and download.
> We repeat each measurement and report the **median**, because one slow outlier shouldn't decide the result.
>
> Speedup is sequential time divided by the parallel time. Efficiency is speedup divided by the number of threads: 100% would be perfect scaling.
> We deliberately **do not** report a 'GPU efficiency', because there's no honest processor count to divide by.
>
> One finding from the project is worth highlighting. In Phase 5 we noticed GPU results were inconsistent. Investigating, we found the laptop GPU idles at a low clock speed and needs around **half a second of continuous work** to reach full speed.
> As this table shows, the *same* kernel measured anywhere from 17 ms down to 1.7 ms depending only on warm-up. We changed the shared timing code so the GPU always warms up for at least 500 ms. Results became stable, and we re-measured the earlier phases.
> That's the kind of thing you only discover when you measure carefully."

---

## 8. Workload 1: Matrix multiplication

**On screen**
> **C = A × B** (float32), 2·n³ floating-point operations, **compute-bound**
>
> | Implementation | Idea |
> |---|---|
> | Sequential | cache-friendly i-p-j loop order |
> | OpenMP | output rows split across threads |
> | CUDA global | one thread per output element, reads from global memory |
> | CUDA tiled | 16×16 tiles in **shared memory**, so ~16× less memory traffic |
>
> **1024³:** sequential 93.3 ms · OpenMP (8 thr) 18.8 ms · CUDA global 3.44 ms kernel · CUDA tiled **2.64 ms** kernel / 4.05 ms end-to-end (≈ 813 GFLOPS, **23× faster end-to-end**)
> **2048³:** sequential 2,415 ms · OpenMP (16 thr) 157 ms (15.4×) · CUDA tiled 33.6 ms end-to-end (**72×**)

**Say**
> "Matrix multiplication is the classic GPU success story. It does a lot of arithmetic for each byte of data: compute-bound.
>
> The naive GPU version gives each thread one output element, but every thread re-reads whole rows and columns from slow global memory.
> The **tiled** version loads 16×16 blocks into fast shared memory once and reuses them 16 times. That makes it about **1.3× faster than the naive kernel**.
>
> End-to-end, including copying the matrices, the GPU is **23× faster** at 1024 and **72× faster** at 2048. The bigger the problem, the more the arithmetic outweighs the copy.
>
> Correctness: the GPU uses fused multiply-add, which rounds slightly differently. So we validate with a tolerance that scales with the matrix size. The OpenMP result is **bit-identical** to sequential."

---

## 9. Workload 2: Reduction

**On screen**
> **Sum of n float64 values**: one addition per 8 bytes, **memory-bound**
>
> | Implementation | Idea |
> |---|---|
> | Sequential | left-to-right loop |
> | OpenMP | `reduction(+:sum)`: private partial sums |
> | CUDA basic | interleaved tree in shared memory, repeated passes |
> | CUDA optimized | grid-stride loop + **warp shuffles**, exactly 2 kernel launches |
>
> **10⁷ values:** sequential 5.28 ms · optimized kernel **0.53 ms (152 GB/s)** · but end-to-end **7.7 ms**, so the **GPU is slower than the CPU** (0.7×)

**Say**
> "Reduction, adding up an array, is the counter-example.
>
> The optimized kernel is genuinely good: 0.53 milliseconds, reading memory at about 150 GB/s. That's 4× faster than our basic kernel.
>
> But to use it, we first have to copy 80 MB over PCIe, which takes about 7 ms. The CPU can add the numbers up in 5 ms *where they already are*.
> So end-to-end **the GPU loses**. One addition per 8 bytes is just not enough work to pay for the trip.
>
> **Lesson:** a GPU pays off for a memory-bound operation only when the data already lives on the GPU.
>
> We also handled floating-point carefully. Addition in a different order rounds differently, so we validate against a compensated (Kahan-style) sum with a mathematically rigorous error bound."

---

## 10. Workload 3: Histogram

**On screen**
> **Count values into bins**: many threads updating the **same counters**, so **contention**
>
> | Implementation | Idea |
> |---|---|
> | Sequential | single pass |
> | OpenMP | **private histogram per thread**, then a parallel merge |
> | CUDA global atomics | one `atomicAdd` per element |
> | CUDA shared memory | **per-warp sub-histograms** in shared memory |
>
> **10⁷ values, 256 bins:** global atomics: uniform data 2.66 ms vs **concentrated data 5.34 ms** (95% in one bin, so 2× slower) · shared-memory kernel: **0.29–0.30 ms for both**

**Say**
> "The histogram introduces **contention**. When two threads add to the same bin at the same moment, the hardware has to serialise them.
>
> We tested four input distributions, from uniform to *concentrated*, where 95% of values land in a single bin.
> With global atomics, the concentrated data is **twice as slow**, purely from contention: same amount of work, different data.
>
> Our optimized kernel gives every warp its own private sub-histogram in fast shared memory, then merges once per block. It runs in **0.3 ms regardless of the data**. That's up to 19× faster than the atomic version.
>
> The CPU version has no contention at all: each thread has its own private histogram, and we merge them at the end. We never use one shared histogram with locks.
>
> Correctness here is **exact**: every bin must match an independent reference, and the counts must add up to n."

---

## 11. Workload 4: Sorting

**On screen**
> **Sort n int32 keys**
>
> | Implementation | Idea |
> |---|---|
> | Sequential | `std::sort` |
> | OpenMP | sort chunks in parallel, then **merge-path** parallel merge |
> | CUDA basic radix | 32 passes × 1 bit, our own device-wide prefix sum |
> | CUDA optimized radix | 8 passes × 4 bits, tile histograms + shared-memory local sort |
>
> **10⁷ random keys:** `std::sort` 959 ms · OpenMP (8 thr) 126 ms · basic radix 86 ms · optimized radix **19.8 ms end-to-end (48×)**
> **10⁷ already-sorted keys:** `std::sort` only 164 ms, so the GPU is "just" 8× faster, and **16-thread OpenMP (15.7 ms) beats the GPU end-to-end (20.5 ms)**

**Say**
> "Sorting shows **data dependence**.
>
> On the GPU we wrote radix sort from scratch, including our own parallel prefix sum: no libraries.
> Signed integers need a trick: radix sort orders unsigned bit patterns, so we flip the sign bit, sort, and flip it back.
> The optimized version uses 4 bits per pass instead of 1, so 8 passes instead of 32. It's **10× faster** than the basic one.
>
> On random data, the GPU is **48× faster** than `std::sort`. But `std::sort` is very fast on already-sorted data, while radix sort always does the same work.
> On sorted data, 16 OpenMP threads actually **beat the GPU** once copying is included.
>
> On the CPU side, the clever part is the merge. A naive parallel merge leaves threads idle in the last rounds. We split each merge with a **merge-path binary search**, so every thread stays busy."

---

## 12. Workload 5: Monte Carlo π

**On screen**
> **Random points in a square: fraction inside the quarter circle ≈ π/4**, **embarrassingly parallel**
>
> * Counter-based RNG (SplitMix64): sample *i* depends only on (seed, *i*)
> * **Integer** coordinates in [0, 2³¹), with an exact test x² + y² ≤ 2⁶²
> * CUDA: grid-stride kernel, warp-shuffle reduction, **one atomic per block**
>
> **10⁸ samples:** sequential 261 ms · OpenMP (8 thr) 38.9 ms · CUDA **1.80 ms end-to-end (145×)**, ≈ 58 billion samples/s
> π ≈ 3.141466 · |error| 1.3×10⁻⁴ · theoretical standard error 1.6×10⁻⁴

**Say**
> "Monte Carlo is the opposite of reduction: lots of computation, almost no data. The GPU generates every random point itself, and only one number, the final count, is copied back.
> Result: **145× faster end-to-end**.
>
> Reproducibility was the interesting design problem. A normal random generator has *state*, which can't be shared fairly between threads.
> We use a **counter-based** generator: the random numbers for sample *i* are a pure function of the seed and *i*. We also use *integers*, not floating point.
> So the CPU and GPU evaluate **exactly the same points** and must produce **exactly the same count**, and they do.
>
> An important honesty point: **a faster implementation is not more accurate.** All three versions compute the same estimate.
> Accuracy depends only on the number of samples, and improves like 1 over √N: 100× more samples, 10× more accuracy. Our measured error matches the theory."

---

## 13. Big-picture lessons across all five

**On screen**

| Workload | Character | GPU end-to-end at 10⁷–10⁸ | Why |
|---|---|---|---|
| Monte Carlo | compute-heavy, no input | **145×** | nothing to copy |
| Matrix multiplication | compute-bound | **23–72×** | arithmetic ≫ copying |
| Sorting (random) | many passes | **48×** | fast radix kernel, CPU is slow |
| Histogram | contention | **≈ 3–4×** | copying ≫ 0.3 ms kernel |
| Reduction | memory-bound | **0.7× (slower)** | copying > CPU's whole job |

> 1. **Arithmetic per byte decides whether the GPU wins.**
> 2. **Transfers are part of the cost.** Kernel-only speedups can mislead.
> 3. **Data matters:** contention (histogram), presortedness (sorting).
> 4. **CPU threads don't scale linearly:** memory bandwidth, hybrid cores, overheads.
> 5. **Small inputs favour the CPU:** fixed costs of threads and kernel launches.

**Say**
> "Putting the five side by side tells one coherent story.
>
> The GPU's advantage is decided by **how much work there is per byte moved**. Monte Carlo moves nothing and gains 145×. Reduction moves 80 MB to do one addition per value, and *loses*.
>
> Transfer time is not a footnote. Always ask whether a speedup is kernel-only or end-to-end.
>
> **The data itself** changes the answer: concentrated histograms slow atomics down, and presorted arrays make the CPU baseline much faster.
>
> On the CPU, **doubling threads doesn't double speed**. All cores share memory bandwidth, and our CPU mixes fast and slow cores. Efficiency was typically 40–80%, and approached 100% only for compute-heavy work.
>
> For small inputs, a few thousand elements, the fixed cost of starting threads or launching kernels is bigger than the work itself, so the simple sequential loop wins."

---

## 14. Live demo: the dashboard

**On screen:** switch to the browser at **http://localhost:8501**.

> **Before the presentation:** from `D:\PAGP`, run `python -m streamlit run dashboard/app.py`. Open the page once so the GPU probe has run.
> Navigate with the **sidebar only**: reloading the browser tab starts a new, empty session.

**Demo**

1. **Overview page**
   > "The dashboard first shows what it actually detected: the native engine is loaded, 16 CPU threads, and our RTX 3050 with 6 GB. This comes from a real probe that runs a test kernel. If there were no GPU, it would say so, and hide the CUDA options."

2. **Experiment Workspace → Matrix Multiplication**
   > "This is one workspace for all five problems. I pick a workload, and the controls change to match it."
   * Show the implementation chips, then select sizes **256, 512 and 1024**.
   * Point at the **Plan** panel: "It tells me exactly how many runs this will be, and it validates every input against the engine's real limits."
   * Press **Run experiment** (about 10 s).
   > "Every row is validated. Here is the time breakdown: the grey bar is the CPU, and the GPU bars are split into upload, kernel and download. Here's the speedup, and here is how it scales with matrix size."

3. **Switch to Histogram:** pick **1M**, **256 bins**, distributions **uniform + concentrated**, then run.
   > "Now the contention effect live: look at the global-atomic kernel on concentrated data versus the shared-memory kernel." (Open the *Distribution & contention* tab and show the actual histogram.)

4. **Monte Carlo (optional):** samples **1M + 100M**, threads **4, 8, 16**, then run.
   > "This shows the π estimate converging, and a thread-scaling sweep."

5. **Performance Analytics**
   > "These observations are *generated from what we just ran*. For example: where the GPU starts to beat the CPU, how OpenMP efficiency drops as threads increase, and how much GPU time is spent copying. Nothing here is pre-written."

6. **Experiment History:** select two rows, then **Compare in Comparison Studio**.
   > "The comparison flags when configurations differ, so we never compare apples with oranges. And everything exports to CSV."

**Fallback if the GPU is unavailable on the day:** the dashboard hides the CUDA variants and shows a warning. Say:
> "This is our 'no silent fallback' rule in action. The CPU modes still work."

---

## 15. Testing and verification

**On screen**
> * **300** native self-test checks (C++), all passing
> * **358** Python tests (pytest), all passing
> * Independent references: NumPy, `math.fsum`, exact integer edge tables, a CPU radix sort, and a NumPy re-implementation of the random generator
> * Negative tests: invalid inputs, null pointers, wrong references, a **hidden GPU**
> * Dashboard tested with Streamlit's AppTest: every page renders; experiments run from the UI

**Say**
> "We tested at three levels.
>
> **The native self-test**, 300 checks, runs every implementation against an independent reference across many sizes and edge cases. That includes tiny inputs, odd sizes, extreme integer values and every data distribution.
> It also checks that bad input is *rejected*, and that a deliberately wrong reference is *caught*. That proves the validator isn't just saying yes.
>
> **358 Python tests** cover the bindings, the experiment runner and the dashboard. One trick we used throughout: we hide the GPU from a test process. That confirms CUDA modes report 'unavailable' instead of silently running on the CPU.
>
> **The dashboard** is tested by actually rendering every page and clicking Run in an automated browser-like harness."

---

## 16. Challenges we solved

**On screen**
> * GPU invisible at the start (laptop in power-saving GPU mode)
> * Two MSVC versions installed: the build was pinned to 19.39
> * Laptop on battery: GPU throttled to 457 MHz, so benchmarks were redone on AC
> * GPU clock ramp-up: added a time-based warm-up
> * CPU turbo varies during long runs: compare within the same run
> * DLL locked by the running dashboard: rebuild only when it is stopped

**Say**
> "A few real-world problems we hit.
>
> At the very start, Windows couldn't even see the GPU: the laptop was in a power-saving GPU mode.
> The machine had two compiler versions, so we pinned the build and made it fail loudly on the wrong one.
>
> We found our early GPU numbers were throttled because the laptop was on battery. We then discovered the clock ramp-up effect I described earlier, and fixed the methodology.
>
> We also observed that even the *CPU* baseline varies by up to 2× over long runs, because of turbo and power limits. So our advice, and our practice, is to compare implementations measured in the same run.
>
> These are exactly the kinds of effects a performance engineer has to recognise rather than report as results."

---

## 17. Limitations and future work

**On screen**
> **Limitations:**
> * Results are from one laptop; absolute numbers will differ elsewhere.
> * Dashboard history is per browser session (export CSV to keep it).
> * One CUDA variant for Monte Carlo; data is copied from pageable host memory.
>
> **Future work:**
> * Pinned memory and CUDA streams to overlap copies with computation
> * Keep data resident on the GPU across chained operations
> * 8-bit radix digits; 32-bit random generators for the GPU
> * Run the same lab on other GPUs and CPUs

**Say**
> "Our numbers are specific to this laptop, and the lab is designed so anyone can re-run it on their own hardware.
>
> The obvious next steps attack the transfer bottleneck we found everywhere. *Pinned* memory makes copies faster, and *streams* let the GPU compute while it's still copying. Better still, keep data on the GPU across several operations, which would turn our reduction result around."

---

## 18. Conclusion

**On screen**
> **What we built:**
> * A C++/CUDA engine: 5 parallel problems × 3 execution models, 19 implementations
> * Rigorous, validated, reproducible benchmarking
> * A Python orchestration layer and an interactive 6-page dashboard
>
> **What we learned:** parallel performance is a property of the **problem, the data and the whole pipeline**, not just of the hardware.

**Say**
> "To summarise. In PAGP we built a complete parallel computing laboratory: five problems, each implemented sequentially, with OpenMP and with CUDA. That's nineteen implementations in total, all validated against independent references and measured with a carefully designed methodology. You can explore all of it in an interactive dashboard.
>
> And the main lesson: the GPU isn't automatically faster. It wins big when there's a lot of computation per byte. It's held back by data transfers, contention and fast CPU baselines. And sometimes, as with reduction, a well-written multi-threaded CPU program is the better choice.
>
> Thank you. We're happy to take questions, and to run any experiment you'd like to see live."

---

## Q&A preparation

**Q: Why is the GPU slower for reduction if its kernel is 10× faster?**
> The kernel takes 0.53 ms, but copying 80 MB to the GPU takes about 7 ms. The CPU finishes the entire sum in about 5 ms on data it already has. End-to-end, the copy dominates.

**Q: Why not report GPU efficiency like OpenMP efficiency?**
> Efficiency needs a processor count P. For a CPU, P is the number of threads. A GPU has no equivalent: CUDA cores aren't independent processors. Any P we chose would be invented, so we don't report it.

**Q: How do you know the GPU results are correct?**
> Every run is compared with an independent reference.
> * Histogram, sorting and Monte Carlo must match **exactly**, since they're integer results.
> * Matrix multiplication uses a tolerance that scales with the matrix size, because of fused multiply-add rounding.
> * Reduction uses a rigorous floating-point error bound.
>
> We also test that a corrupted reference is detected.

**Q: Why does OpenMP efficiency fall with more threads?**
> * All cores share the same memory bandwidth.
> * Our CPU mixes 6 performance cores with 4 slower efficiency cores.
> * Hyper-threads share execution units.
> * For short runs, the fixed cost of starting and joining the threads matters.

**Q: Why does sorting speedup depend on the dataset?**
> `std::sort` is much faster on already-sorted data (164 ms vs 959 ms), while radix sort always performs the same 8 passes. The GPU didn't get slower; the CPU baseline got faster.

**Q: Why integer coordinates for Monte Carlo?**
> Converting random bits to floating-point numbers can differ subtly between CPU and GPU compilers. Integer arithmetic is exact everywhere, so all implementations evaluate identical points and must return identical counts. That makes correctness checkable exactly.

**Q: Isn't 145× unrealistically high?**
> It's end-to-end and measured. Monte Carlo needs no input data and returns one number. The GPU evaluates about 58 billion samples per second, against about 0.3–0.7 billion per second on one CPU core.
> Note that the sequential CPU baseline also slows down in long runs because of turbo limits, which inflates very large speedups somewhat. That's why we recommend comparing within the same run.

**Q: What was the hardest part?**
> Getting *trustworthy* measurements rather than fast code: discovering the battery throttling, the GPU clock ramp-up and CPU turbo decay, and designing the methodology around them.

**Q: Can it run without an NVIDIA GPU?**
> Yes. The CPU modes work, and the CUDA modes are hidden or reported as unavailable. There's never a CPU fallback disguised as GPU results.

---

### Appendix: commands for the presenter

Build the native engine (dashboard must be stopped):
```powershell
cmd /c scripts\build.cmd Release --clean
```

Native correctness tests and benchmarks:
```powershell
.\build\bin\pcl_selftest.exe
```

Python test suite:
```powershell
python -m pytest tests -q
```

Launch the dashboard (from `D:\PAGP`), then open http://localhost:8501:
```powershell
python -m streamlit run dashboard/app.py
```

Command-line example:
```powershell
python -m engine.runner --problem monte_carlo --samples 1000000,100000000 --threads 8 --reps 5
```
