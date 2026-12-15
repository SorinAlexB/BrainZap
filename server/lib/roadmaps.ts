import { readFile } from "node:fs/promises";
import { join } from "node:path";

export type Depth = "know" | "use" | "master";
export type Topic = { name: string; depth: Depth; covers?: string[]; learn?: string[] };
export type Stage = {
  title: string; weeks?: number; note?: string; topics: Topic[]; project?: string;
  levels?: string[]; milestone?: string; certs?: string[];
  shared_with?: { roadmap: string; stage: number }[];
};
export type Specialisation = { title: string; builds_on?: string; roles?: string; certs?: string[]; capstone?: string; stages: Stage[] };
export type Roadmap = { id: string; name: string; blurb: string; core: Stage[]; specialisations?: Specialisation[] };
/** k: bz = a BrainZap chapter, bk = a chapter in the owner's books, ex = a free resource. */
export type Ref = { k: "bz" | "bk" | "ex"; t: string; u?: string; soon?: 1 };
export type RoadmapData = { roadmaps: Roadmap[]; refs: Record<string, Ref> };

let cached: RoadmapData | null = null;
export async function getRoadmaps(): Promise<RoadmapData> {
  if (cached) return cached;
  try {
    cached = JSON.parse(await readFile(join(process.cwd(), "content", "generated", "roadmaps.json"), "utf8")) as RoadmapData;
  } catch {
    return { roadmaps: [], refs: {} };
  }
  return cached;
}
