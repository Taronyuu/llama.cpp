# 08 - fio results on the 9100 Pro (the falsifier, finally run)

First real drive measurement on `ai-research`. All runs `--direct=1` on `/opt/fiotest`, which sits
on `nvme0n1p2` (the passthrough 9100 Pro), during the model download, so the numbers are
conservative if anything.

| Test | Result |
|---|---|
| Sequential 1 MiB, QD32, 30 s | **6.86 GB/s**, p99 190 us |
| **Random 3 MiB, QD32, 30 s** | **9.67 GB/s** (9219 MiB/s), p99 392 us, p99.9 816 us |
| Random 4 KiB, QD32, 20 s | 83.6 MB/s, **20,412 IOPS** |
| **Random 3 MiB, QD1**, 20 s | **9.68 GB/s** (9227 MiB/s) |

## The falsifier passes

`H-redteam-plan.md:264,274` set the falsifier at "a fio run at QD=32 on the 9100 Pro giving
< 4 GB/s". Measured 9.67 GB/s, so the streaming math in HANDOVER survives, and the 7 GB/s figure
the project assumed was conservative.

## What this means for decode

Expert reads are large and 3 MiB-grained. Every expert is 18.8 MB at the shipped 4-bit, which is
several 2-3 MiB reads, so the 3 MiB random number is the right one to use.

| Scenario | Bytes per token | Ceiling from the drive alone |
|---|---|---|
| Q4, zero cache hits | 4.51 GB | **2.14 tok/s** |
| Q2, zero cache hits | 2.26 GB | 4.28 tok/s |
| Q4, 50% hits | 2.26 GB | 4.28 tok/s |
| Q4, 80% hits | 0.90 GB | 10.7 tok/s |

So the drive alone permits ~2 tok/s cold at Q4. Everything above that has to come from hit rate,
from RAM, or from doing fewer reads (ubatch sharing, speculation).

Two things worth noting:

1. **QD1 is as fast as QD32** (9.68 vs 9.67 GB/s). At 3 MiB per request a single outstanding read
   already saturates the link, so queue depth is not the lever it usually is. Prefetch depth still
   matters for hiding latency, but not for bandwidth.
2. Sequential 1 MiB is *slower* than random 3 MiB (6.86 vs 9.67). Larger requests extract more
   from this drive, which supports the existing 64 MiB staging-ring design.

## Small random reads: 20,412 IOPS, and why that number is not the box

4 KiB QD32 gave **20,412 IOPS, 83.6 MB/s** in the first pass. That was recorded here as a VM
storage-path limit. **It is not.** Verified 2026-12-14 from inside the guest:

- `0000:02:00.0` is a Non-Volatile memory controller, Samsung 9100 PRO 1TB, link at
  `32.0 GT/s PCIe x4`: the drive is passed through as a real PCIe device, Gen5 x4.
- `/` is `nvme0n1p2` on that device (`nvme0n1`, 931.5G).
- The virtio-scsi controller (`09:01.0`) carries `sda` (100G QEMU HARDDISK) and `sr0`, not the
  model and not the test file.

So there is no virtio queue in the path. The measurement was taken **while `hf download` was
writing to the same filesystem at up to 46 MB/s**, and it is a 20-second window against a drive
under concurrent write pressure. It is not a ceiling and it must not be used as one.

Correct position until re-measured: the drive's small-read behaviour on this box is **unknown**.
AC 7 in the spec re-runs 4 KiB and 3 MiB with the download stopped. Only then does the Engram
argument get a number.

Why the Engram question still matters, independently of the answer: the table is 202.8 GB read a
few rows at a time per token, so either the drive handles small reads well and no work is needed,
or it does not and the fix is batching those reads per step. Both are cheap to do once, and the
second is wasted effort if the first is true.

## Update to the decode bands

The prior work's bands assumed 7 GB/s. At 9.67 GB/s cold decode at Q4 is 2.1 tok/s rather than 1.4,
and at Q2 it is 4.3 rather than 2.9. The bands in `02-research-inventory.md` shift up by about 38%
for the drive-bound cases only. RAM-bound and VRAM-bound cases are unchanged.

These 3 MiB and sequential figures were measured during the download as well, so they too are a
floor rather than a ceiling. They are large enough requests that a concurrent 46 MB/s writer
distorts them far less than the 4 KiB case, which is why they are used above and the 4 KiB one is
not.

## Reproduce

```bash
fio --name=rand3m --filename=/opt/fiotest --size=16G --rw=randread --bs=3M \
    --iodepth=32 --direct=1 --runtime=30 --time_based --group_reporting
fio --name=rand4k --filename=/opt/fiotest --size=4G --rw=randread --bs=4k \
    --iodepth=32 --direct=1 --runtime=20 --time_based --group_reporting
```
