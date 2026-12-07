import type { CallGraph, GraphNode } from "./callGraphModel";

/*
 * The packed layout, for drawing a big run with every call. A plain tree layout gives a run with fan-out 84 a
 * column 84 cards tall, and a 700-call run a strip 700 cards long. This one keeps the tree's left-to-right
 * reading and folds the two shapes that make it long:
 *
 *  1. A fan-out of leaf calls (BLOCK_MIN or more children with no children of their own) packs into one grid
 *     block beside its parent, sized to the target aspect, with one edge from the parent to the block.
 *  2. Many sibling subtrees (more than WRAP_MIN) wrap into columns whose height aims at the same aspect, so the
 *     whole run lands near the shape of the pane instead of a line.
 *
 * Bottom-up, one pass, O(n). Pure; positions are top-left corners in px.
 */

export const BLOCK_MIN = 6;
export const WRAP_MIN = 6;
/** Width over height that packed regions aim at: about the graph pane's. */
export const ASPECT = 1.6;

export interface PackSpec {
  cardW: number;
  cardH: (n: GraphNode) => number;
  /** Parent card to its children's region. */
  depthGap: number;
  /** Between stacked parts, and between wrapped columns. */
  gap: number;
  colGap: number;
  /** Between cards inside a block, and the block's inner padding and label band. */
  cellGapX: number;
  cellGapY: number;
  pad: number;
  labelH: number;
  /** Which leaves may go into a block; the rest stay cards. Default: every leaf. */
  blockable?: (n: GraphNode) => boolean;
}

export interface Block {
  id: string;
  parentKey: string;
  x: number;
  y: number;
  w: number;
  h: number;
  keys: string[];
}

export interface Packed {
  pos: Map<string, { x: number; y: number }>;
  blocks: Block[];
  /** Child key → the block that holds it (its edge comes from the block, not the parent). */
  inBlock: Map<string, string>;
  width: number;
  height: number;
}

interface Box {
  w: number;
  h: number;
  place: (x: number, y: number) => void;
}

export function packLayout(graph: CallGraph, s: PackSpec): Packed {
  const pos = new Map<string, { x: number; y: number }>();
  const blocks: Block[] = [];
  const inBlock = new Map<string, string>();

  const blockBox = (parent: GraphNode, leaves: GraphNode[]): Box => {
    const cellW = s.cardW + s.cellGapX;
    const cellH = Math.max(...leaves.map(s.cardH)) + s.cellGapY;
    const cols = Math.max(1, Math.min(leaves.length, Math.round(Math.sqrt((ASPECT * leaves.length * cellH) / cellW))));
    const rows = Math.ceil(leaves.length / cols);
    const w = cols * cellW - s.cellGapX + 2 * s.pad;
    const h = rows * cellH - s.cellGapY + 2 * s.pad + s.labelH;
    const id = `${parent.key}#block`;
    for (const l of leaves) inBlock.set(l.key, id);
    return {
      w,
      h,
      place: (x, y) => {
        blocks.push({ id, parentKey: parent.key, x, y, w, h, keys: leaves.map((l) => l.key) });
        leaves.forEach((l, i) => pos.set(l.key, { x: x + s.pad + (i % cols) * cellW, y: y + s.pad + s.labelH + Math.floor(i / cols) * cellH }));
      },
    };
  };

  /** Stack parts top to bottom, wrapping into columns when there are many. */
  const region = (parts: Box[]): Box => {
    const area = parts.reduce((a, p) => a + (p.w + s.colGap) * (p.h + s.gap), 0);
    const tallest = Math.max(...parts.map((p) => p.h));
    const targetH = parts.length > WRAP_MIN ? Math.max(tallest, Math.sqrt(area / ASPECT)) : Infinity;
    const cols: Box[][] = [[]];
    let colH = 0;
    for (const p of parts) {
      if (colH > 0 && colH + p.h > targetH) {
        cols.push([]);
        colH = 0;
      }
      cols[cols.length - 1].push(p);
      colH += p.h + s.gap;
    }
    const colW = cols.map((c) => Math.max(...c.map((p) => p.w)));
    const colHs = cols.map((c) => c.reduce((a, p) => a + p.h, 0) + s.gap * (c.length - 1));
    const w = colW.reduce((a, b) => a + b, 0) + s.colGap * (cols.length - 1);
    const h = Math.max(...colHs);
    return {
      w,
      h,
      place: (x, y) => {
        let cx = x;
        cols.forEach((c, i) => {
          let cy = y + (h - colHs[i]) / 2;
          for (const p of c) {
            p.place(cx, cy);
            cy += p.h + s.gap;
          }
          cx += colW[i] + s.colGap;
        });
      },
    };
  };

  const boxOf = (n: GraphNode): Box => {
    const ch = s.cardH(n);
    if (!n.children.length) return { w: s.cardW, h: ch, place: (x, y) => pos.set(n.key, { x, y }) };
    const leaves = n.children.filter((c) => !c.children.length && (s.blockable?.(c) ?? true));
    const packLeaves = leaves.length >= BLOCK_MIN;
    const inLeaves = new Set(leaves);
    const parts: Box[] = [];
    let blockAdded = false;
    for (const c of n.children) {
      if (packLeaves && inLeaves.has(c)) {
        if (!blockAdded) parts.push(blockBox(n, leaves));
        blockAdded = true;
        continue;
      }
      parts.push(boxOf(c));
    }
    const r = region(parts);
    const h = Math.max(ch, r.h);
    return {
      w: s.cardW + s.depthGap + r.w,
      h,
      place: (x, y) => {
        pos.set(n.key, { x, y: y + (h - ch) / 2 });
        r.place(x + s.cardW + s.depthGap, y + (h - r.h) / 2);
      },
    };
  };

  const root = boxOf(graph.root);
  root.place(0, 0);
  return { pos, blocks, inBlock, width: root.w, height: root.h };
}
