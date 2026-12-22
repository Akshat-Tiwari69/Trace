import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { STAY_TIMER_SCRIPT } from "./stay-timer";

describe("STAY_TIMER_SCRIPT", () => {
  let hidden: boolean;
  let leave: () => void;

  beforeEach(() => {
    hidden = false;
    vi.useFakeTimers();
    vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new Error("offline"))));
    vi.spyOn(document, "hidden", "get").mockImplementation(() => hidden);
    const listen = vi.spyOn(document, "addEventListener").mockImplementation(() => {});
    new Function(STAY_TIMER_SCRIPT)();
    expect(listen).toHaveBeenCalledWith("visibilitychange", expect.any(Function));
    leave = listen.mock.calls[0][1] as () => void;
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("asks for the page headers while the tab is in front", () => {
    vi.advanceTimersByTime(30_000);
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(fetch).toHaveBeenCalledWith("/", expect.objectContaining({ method: "HEAD" }));
  });

  it("asks once when the tab is left and then stays quiet", () => {
    hidden = true;
    leave();
    vi.advanceTimersByTime(45_000);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
