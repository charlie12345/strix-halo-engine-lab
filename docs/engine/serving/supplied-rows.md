# Supplied embedding rows in fixed-KV cohorts

`CohortRequest::embeds` owns the embedding leases of one request. Before prefill,
the scheduler passes the table to `CohortBackend::bind_lane_embeds`. Backends
without `supports_embed_rows()` refuse the binding.

`FixedKvCohort` admits a decoder with `embed_width()` and
`prefill_slot_spliced(slot, ids, first, final, splice)`. Each bounded prompt piece
resolves its virtual IDs through the slot's table. The resident decoder uses the
same supplied-row append body as serial prefill, including chunk-relative slices,
embedding normalization and the selected slot's KV and recurrent state.

The table remains live until slot release. Supplied-row requests bypass token-only
prefix and conversation retention, whose entries do not own embedding leases.
They use one-row target decode. While a table is bound, the backend declines
grouped, mixed and verify-window prompt execution; ordinary prompt pieces remain
available alongside decoding lanes. Text requests without a table retain their
existing decoder calls.

Host fixtures cover slot selection, chunk cuts, payload resolution, missing
handles and release before slot reuse. Device token/logit/state parity and the
public warning-set build remain required before native qualification.
