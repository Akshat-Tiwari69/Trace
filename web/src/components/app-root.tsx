"use client";

import { useEffect, useState } from "react";

import { CityPicker } from "@/components/city-picker";
import { ResilienceStudio, type StudioSource } from "@/components/resilience-studio";
import { initialAnalysis, initialAoi } from "@/lib/model";

function initialSource(search: string): StudioSource | null {
  const aoi = initialAoi(search);
  if (aoi) return { kind: "atlas", aoi };
  const jobId = initialAnalysis(search);
  return jobId ? { kind: "analysis", jobId } : null;
}

// The static export has one page: ?city= opens a city's studio, ?analysis= a
// georeferenced upload, and anything else shows the picker.
export function AppRoot() {
  const [source, setSource] = useState<StudioSource | null | undefined>(undefined);

  useEffect(() => {
    queueMicrotask(() => setSource(initialSource(window.location.search)));
  }, []);

  if (source === undefined) return null;
  if (!source) return <CityPicker />;
  return <ResilienceStudio key={source.kind === "atlas" ? source.aoi : source.jobId} source={source} />;
}
