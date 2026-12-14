import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";

import { SITE_URL } from "@/lib/site";

import "./globals.css";

const publicSans = localFont({
  src: "./fonts/public-sans-latin.woff2",
  weight: "100 900",
  style: "normal",
  variable: "--font-sans",
  display: "swap",
});

const fraunces = localFont({
  src: "./fonts/fraunces-latin.woff2",
  weight: "600",
  style: "normal",
  variable: "--font-display",
  display: "swap",
});

const TITLE = "TRACE — Route Resilience Field Atlas";
const DESCRIPTION = "Explore, stress-test, compare and recover an urban road network from satellite-derived evidence.";
// 1200×630 link-preview card for LinkedIn, X and Slack.
const PREVIEW = { url: "/og.png", width: 1200, height: 630, alt: "TRACE — Route Resilience: which junctions a city's road network depends on" };

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: { default: TITLE, template: "%s — TRACE" },
  description: DESCRIPTION,
  applicationName: "TRACE",
  robots: { index: true, follow: true },
  openGraph: { type: "website", siteName: "TRACE — Route Resilience", title: TITLE, description: DESCRIPTION, url: "/", images: [PREVIEW] },
  twitter: { card: "summary_large_image", title: TITLE, description: DESCRIPTION, images: [PREVIEW] },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  colorScheme: "light",
  themeColor: "#0b1413",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${publicSans.variable} ${fraunces.variable}`}>
      <body>{children}</body>
    </html>
  );
}
