"use client";

import { useEffect, useState } from "react";

import { fetchVersion, releaseLabel, type VersionInfo } from "@/lib/api";

/** "Release v2.0.0 · model a4-roadseg-v4", from the live /api/v1/version. */
export function ReleaseBadge() {
  const [version, setVersion] = useState<VersionInfo | null>(null);
  useEffect(() => {
    fetchVersion().then(setVersion).catch(() => setVersion(null));
  }, []);
  const label = version ? releaseLabel(version) : null;
  return label ? <small className="release-line">{label}</small> : null;
}
