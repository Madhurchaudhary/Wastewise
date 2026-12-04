-- Multi-object detection: every waste object found in a photo is stored with the prediction.
--   detections      [{box:[x0,y0,x1,y1] (0..1), category, confidence, is_confident, top_predictions,
--                     item, item_confidence, detection_score, matched_query, source_agreement}, ...]
--   detection_meta  {available, model_name, model_version, inference_time_ms}
--   object_count    derived, used by the history list without fetching the whole array
-- RLS is unchanged: the existing row policies on public.predictions cover the new columns.

alter table public.predictions
  add column if not exists detections jsonb not null default '[]'::jsonb,
  add column if not exists detection_meta jsonb;

alter table public.predictions
  drop constraint if exists predictions_detections_is_array;
alter table public.predictions
  add constraint predictions_detections_is_array
  check (jsonb_typeof(detections) = 'array' and jsonb_array_length(detections) <= 20);

alter table public.predictions
  add column if not exists object_count smallint
  generated always as (jsonb_array_length(detections)) stored;
