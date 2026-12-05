import { createContext, useContext } from "react";
import type { Theme } from "./app.tsx";
import type { Job, Model, Overview } from "./lib/types.ts";

export interface Studio {
  overview: Overview | null; models: Model[]; model: Model | undefined; setModelId: (id: string) => void;
  refresh: () => Promise<void>; navigate: (to: string) => void; path: string;
  theme: Theme; setTheme: (t: Theme) => void; jobs: Job[];
  runtime: Runtime; setRuntime: (r: Runtime) => void;
}
export type Runtime = "server" | "browser";
export const StudioContext = createContext<Studio>(null as unknown as Studio);
export const useStudio = () => useContext(StudioContext);
