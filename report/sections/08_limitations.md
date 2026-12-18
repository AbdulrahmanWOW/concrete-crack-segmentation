# 7 Limitations, ethical considerations and future work (Abdulrahman)

**Limitations.**

- **No crack-free images.** Every image in the dataset contains a crack, so the rate of
  false *inspect* decisions on intact concrete is unknown. Stains, joints and dark
  objects already produce false crack pixels (Section 5.1), so on intact surfaces the
  rule may fire too often.
- **Label noise.** The masks are hand-drawn, some are wider than the visible crack and
  some miss secondary cracks (Section 2). This caps the IoU that any method can reach and
  penalises thin, correct masks.
- **Faint and wide cracks.** A pixel must be 30 gray levels darker than its local mean to
  count as crack, so hairline cracks are partly lost, and the inside of wide, spalled
  cracks is not dark enough to be found (Section 5.1).
- **Impulse noise.** The mean filter that gives the best accuracy on these clean photos
  loses 0.094 test IoU under 10 % salt-and-pepper noise, where Pipeline C's median kept
  its accuracy on the development split (Section 4).
- **One dataset, one scale.** All images come from buildings on one university campus and
  are processed at 1/4 scale, where area averaging leaves a crack one pixel wide at full
  resolution with about a quarter of its contrast.
  The block size of 151 pixels is tied to this scale and these lighting conditions.
- **Timing.** Times were measured on one laptop CPU and would differ on other machines.

**Ethical considerations.** The dataset is published under CC BY 4.0 and is cited; it
shows concrete surfaces only, with no people or personal data. The tool supports, and
does not replace, the inspection engineer: a missed crack is the costly error, so the
decision threshold is set low and every *no action* photograph should still be looked at
by a person, while the decision of whether a structure is safe stays with the engineer.
The results are only claimed for photographs like those in the dataset.

**Future work.** Hysteresis thresholding, which grows strong crack pixels into weaker
neighbours, was tried as a fix for faint cracks but lowered the development IoU
(Section 5.1). Line-shaped structuring elements oriented along the crack, a switch from
the mean to the median filter when impulse noise is detected, and an evaluation on
crack-free photographs to measure the false-alarm rate are the next steps.
