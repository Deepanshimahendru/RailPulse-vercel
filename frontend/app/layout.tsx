import type { Metadata } from 'next';
import './globals.css';
export const metadata: Metadata = { title: 'RailPulse | Railway Intelligence', description: 'Explore railway journeys, station history and delay estimates.' };
export default function RootLayout({ children }: Readonly<{children: React.ReactNode}>) { return <html lang="en"><body>{children}</body></html>; }
