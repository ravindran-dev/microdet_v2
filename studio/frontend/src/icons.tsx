// Small inline icon set (24px grid, stroke only). No icon font or external request.
const PATHS: Record<string, string> = {
  home: "M4 11.5 12 4l8 7.5M6.5 10v10h11V10M10 20v-5h4v5",
  detect: "M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6",
  models: "M12 3l8 4.5v9L12 21l-8-4.500v-9zM4.5 7.8 12 12l7.5-4.2M12 12v8.5",
  datasets: "M12 9c4.4 0 8-1.3 8-3s-3.6-3-8-3-8 1.3-8 3 3.6 3 8 3zM4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3",
  train: "M20 12a8 8 0 1 1-2.5-5.8M20 3v4h-4M8 14l2.500-3 2.500 2 3-4",
  validate: "M9 4h6v3H9zM9 5.500H6v15h12v-15h-3M9 13.500l2 2 4-4",
  benchmark: "M4 18a9 9 0 1 1 16 0M12 14l4-5M10.500 15a1.600 1.600 0 1 0 3 0 1.600 1.600 0 1 0-3 0",
  export: "M12 15V4M8 8l4-4 4 4M6 12H4v8h16v-8h-2",
  settings: "M4 7h9M17 7h3M4 17h3M11 17h9M15 9a2 2 0 1 0 0-4 2 2 0 0 0 0 4M9 19a2 2 0 1 0 0-4 2 2 0 0 0 0 4",
  docs: "M12 6c-2-1.500-5-2-8-1.500v14c3-.5 6 0 8 1.500 2-1.500 5-2 8-1.500v-14c-3-.5-6 0-8 1.500zM12 6v14",
  menu: "M4 7h16M4 12h16M4 17h16",
  help: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18M9.500 9.500a2.500 2.500 0 1 1 3.500 2.300c-.7.4-1 .9-1 1.700M12 16.800v.2",
  theme: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 3v18M15 5v14M18 7.500v9",
  play: "M7 5l12 7-12 7z",
  image: "M4 5h11M4 5v15h15v-9M4 17l4.500-5 4 4.500 2.500-2.500 4 4M18 2v6M15 5h6",
  open: "M3 19V5h6l2 2.500h10V19z",
  check: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18M8 12.500l2.800 2.800L16 9.500",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  terminal: "M4 5h16v14H4zM7.500 9.500 10 12l-2.500 2.500M12.500 15h4",
  download: "M12 4v11M8 11l4 4 4-4M5 20h14",
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14M16 16l4.500 4.500",
};

export const Icon = ({ name, size = 18 }: { name: string; size?: number }) => (
  <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={PATHS[name]} /></svg>
);

export const Logo = () => (
  <svg className="logo" width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true">
    <path d="M2 6V3.5C2 2.7 2.7 2 3.5 2H6M14 2h2.5c.8 0 1.5.7 1.5 1.5V6M18 14v2.5c0 .8-.7 1.5-1.5 1.5H14M6 18H3.5C2.7 18 2 17.300 2 16.500V14" />
    <rect x="6.5" y="6.5" width="7" height="7" rx="1" strokeWidth="1.5" />
  </svg>
);
