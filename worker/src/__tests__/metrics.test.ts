import { describe, expect, it } from "vitest";
import { assignSplit, classifyCaptureTier, computeAlignmentMetrics } from "../metrics";

describe("worker metrics", () => {
  it("computes WER, CER, and homophene confusion pairs", () => {
    const m = computeAlignmentMetrics(
      "I dropped my keys under the seat.",
      "I dropped my knees under the seat"
    );
    expect(m.confusionPairs).toEqual([["knees", "keys"]]);
    expect(m.wordAccuracy).toBeGreaterThan(0.85);
    expect(m.charAccuracy).toBeGreaterThan(0.92);
  });

  it("classifies clean vs degraded capture tiers", () => {
    expect(classifyCaptureTier(0.95, 90)).toBe("clean");
    expect(classifyCaptureTier(0.95, 35)).toBe("degraded");
    expect(classifyCaptureTier(0.7, 95)).toBe("degraded");
  });

  it("deterministically assigns 80/20 splits", () => {
    let vals = 0;
    for (let i = 0; i < 200; i++) {
      if (assignSplit(`utt_${i}`) === "val") vals++;
    }
    expect(vals).toBeGreaterThan(20);
    expect(vals).toBeLessThan(65);
  });
});
