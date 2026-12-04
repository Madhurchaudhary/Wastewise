"use client";

import { useEffect, useRef, useState } from "react";
import { AlertTriangle, ChevronDown, ImageOff, Layers } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { CategoryIcon, categoryColor } from "@/components/category-icon";
import { useI18n } from "@/lib/i18n/provider";
import type { DetectedObject } from "@/lib/types";
import { cn, pct } from "@/lib/utils";

/* eslint-disable @next/next/no-img-element -- signed Supabase URLs and data: URLs are not optimisable */

/** The photo with one numbered, category-coloured box per detected object. */
export function ObjectsOverlay({ imageUrl, objects, active, onSelect }: {
  imageUrl: string | null; objects: DetectedObject[]; active: number | null; onSelect: (i: number | null) => void;
}) {
  const { t } = useI18n();
  const imgRef = useRef<HTMLImageElement>(null);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {   // a cached image can finish loading before React attaches onLoad
    setLoaded(Boolean(imgRef.current?.complete && imgRef.current.naturalWidth > 0));
  }, [imageUrl]);
  if (!imageUrl) {
    return (
      <div className="flex aspect-square w-full flex-col items-center justify-center gap-2 rounded-lg border bg-muted p-6 text-center text-sm text-muted-foreground">
        <ImageOff className="h-8 w-8" aria-hidden />{t.objects.noImage}
      </div>
    );
  }
  return (
    <figure>
      <div className={cn("relative w-full overflow-hidden rounded-lg border bg-muted", !loaded && "aspect-[4/3] animate-pulse")}
           data-testid="objects-overlay" data-loaded={loaded}>
        <img ref={imgRef} src={imageUrl} alt={t.objects.overlayAlt} onLoad={() => setLoaded(true)}
             className={cn("block h-auto w-full", !loaded && "absolute inset-0 opacity-0")} />
        {loaded && objects.map((o) => {
          const [x0, y0, x1, y1] = o.box;
          const color = o.is_confident ? categoryColor(o.category) : "var(--warning)";
          const dim = active !== null && active !== o.index;
          return (
            <button
              key={o.index}
              type="button"
              onClick={() => onSelect(active === o.index ? null : o.index)}
              onMouseEnter={() => onSelect(o.index)}
              aria-label={`${o.index}. ${t.categories[o.category]} ${pct(o.confidence)}`}
              aria-pressed={active === o.index}
              className={cn("absolute rounded-md border-[3px] transition-opacity focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2",
                dim ? "opacity-30" : "opacity-100", !o.is_confident && "border-dashed")}
              style={{ left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`, borderColor: color }}
            >
              <span
                className="absolute -left-[3px] -top-[3px] flex items-center gap-1 whitespace-nowrap rounded-br-md rounded-tl-md px-1.5 py-0.5 text-[11px] font-semibold leading-none text-white shadow"
                style={{ background: color }}
              >
                {o.index} · {t.categories[o.category]}{o.is_confident ? "" : "?"} {pct(o.confidence)}
              </span>
            </button>
          );
        })}
      </div>
      <figcaption className="mt-2 text-xs text-muted-foreground">{t.objects.overlayHelp}</figcaption>
    </figure>
  );
}

/** One card per detected object: category, likely item, score, bin and the first disposal steps. */
export function ObjectList({ objects, active, onSelect }: {
  objects: DetectedObject[]; active: number | null; onSelect: (i: number | null) => void;
}) {
  const { t, lang, pick } = useI18n();
  const [open, setOpen] = useState<number | null>(null);
  const bins = new Map<string, { label: string; color: string; n: number }>();
  for (const o of objects) {
    const k = o.guidance.bin;
    const prev = bins.get(k);
    bins.set(k, { label: pick(o.guidance.bin_label), color: o.guidance.color, n: (prev?.n ?? 0) + 1 });
  }

  return (
    <Card data-testid="objects-panel">
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2">
          <Layers className="h-5 w-5" aria-hidden />
          {t.objects.title.replace("{n}", String(objects.length))}
        </CardTitle>
        <p className="text-sm text-muted-foreground">{t.objects.sub}</p>
        {bins.size > 1 && (
          <div className="flex flex-wrap gap-2 pt-1" aria-label={t.objects.binsSummary}>
            {[...bins.values()].map((b) => (
              <span key={b.label} className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: b.color }} aria-hidden />
                {b.label} × {b.n}
              </span>
            ))}
          </div>
        )}
      </CardHeader>
      <CardContent>
        <ol className="space-y-3">
          {objects.map((o) => {
            const color = categoryColor(o.category);
            const expanded = open === o.index;
            return (
              <li
                key={o.index}
                className={cn("rounded-lg border p-3 transition-colors", active === o.index && "ring-2 ring-offset-1")}
                style={active === o.index ? ({ "--tw-ring-color": color } as React.CSSProperties) : undefined}
                onMouseEnter={() => onSelect(o.index)}
                onMouseLeave={() => onSelect(null)}
                data-testid="object-card"
              >
                <div className="flex items-start gap-3">
                  <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-sm font-bold text-white"
                    style={{ background: o.is_confident ? color : "var(--warning)" }}>{o.index}</span>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <CategoryIcon category={o.category} className="h-5 w-5" />
                      <span className="font-semibold">{t.categories[o.category]}{o.is_confident ? "" : "?"}</span>
                      {o.item_label && o.is_confident && <Badge variant="lime">{pick(o.item_label)}</Badge>}
                      {!o.is_confident && (
                        <Badge variant="warning" className="gap-1">
                          <AlertTriangle className="h-3 w-3" aria-hidden />{t.objects.uncertain}
                        </Badge>
                      )}
                    </div>
                    <div className="mt-2 flex items-center gap-2" aria-label={`${t.result.confidence} ${pct(o.confidence, 1)}`}>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-muted">
                        <div className="h-full rounded-full" style={{ width: `${Math.round(o.confidence * 100)}%`, background: o.is_confident ? color : "var(--warning)" }} />
                      </div>
                      <span className="w-14 text-right text-sm font-medium tabular-nums">{pct(o.confidence, 1)}</span>
                    </div>
                    <p className="mt-2 text-sm">
                      <span className="text-muted-foreground">{t.result.bin}: </span>
                      <span className="inline-flex items-center gap-1 font-medium">
                        <span className="h-2.5 w-2.5 rounded-full" style={{ background: o.guidance.color }} aria-hidden />
                        {pick(o.guidance.bin_label)}
                      </span>
                      <span className="text-muted-foreground"> · {pick(o.guidance.recyclable_label)}</span>
                    </p>
                    {!o.is_confident && o.top_predictions.length > 1 && (
                      <p className="mt-1 text-xs text-muted-foreground">
                        {t.objects.alternatives}: {o.top_predictions.slice(1, 3).map((p) => `${t.categories[p.category]} ${pct(p.probability)}`).join(", ")}
                      </p>
                    )}
                    <button type="button" className="mt-2 inline-flex items-center gap-1 text-sm font-medium text-primary hover:underline"
                      aria-expanded={expanded} onClick={() => setOpen(expanded ? null : o.index)}>
                      <ChevronDown className={cn("h-4 w-4 transition-transform", expanded && "rotate-180")} aria-hidden />
                      {t.result.disposal}
                    </button>
                    {expanded && (
                      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
                        {(o.guidance.disposal[lang] ?? []).slice(0, 3).map((s) => <li key={s}>{s}</li>)}
                        {(o.guidance.safety[lang] ?? []).slice(0, 1).map((s) => <li key={s} className="text-[var(--warning)]">{s}</li>)}
                      </ul>
                    )}
                  </div>
                </div>
              </li>
            );
          })}
        </ol>
        <p className="mt-4 text-xs text-muted-foreground">{t.objects.disclaimer}</p>
      </CardContent>
    </Card>
  );
}
