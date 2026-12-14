# Grounded Answer Generation

## Purpose

This module converts hybrid retrieval results into bilingual answers that
retain traceable source citations. It does not submit complaints, access
government complaint records, or claim to be an official government service.

## Components

- `CivicTrackQAService` connects hybrid retrieval to grounded answer generation without coupling the workflow to an HTTP framework.
- `ContextAssembler` selects a bounded number of retrieved passages and
  builds a response-scoped citation registry.
- `JSONGenerationProvider` defines a provider-neutral interface.
- `GeminiProvider` adapts Google's Gen AI Python SDK to that interface.
- `GroundedAnswerGenerator` builds a source-restricted prompt, parses the
  structured response, and validates citation membership and inline markers.

## Request flow

1. Hybrid retrieval returns ranked chunk candidates.
2. Context assembly deduplicates chunks and retains document, page, section,
   language, URL, authority, version and source-hash metadata.
3. The answer generator supplies only those passages to the configured model.
4. The model returns JSON containing an answer, citation IDs, and an
   insufficient-evidence flag.
5. CivicTrack rejects malformed JSON, unknown citation IDs, duplicate IDs,
   and mismatched inline citation markers.
6. Citation metadata is returned from the trusted registry, not authored by
   the model.

## Insufficient evidence

When no usable passages are retrieved, the generator returns a fixed
English or Hindi message without calling an LLM. The model may also report
that the retrieved evidence is insufficient; CivicTrack then returns the
same fixed localized message.

## Gemini configuration

The default model is `gemini-3.5-flash-lite`. The model can be overridden
with `CIVICTRACK_GEMINI_MODEL`.

Install the pinned provider dependency with:

```powershell
pip install -r requirements.txt
```

Set the API key only in the local shell. Never commit an API key:

```powershell
$env:GOOGLE_API_KEY = "YOUR_API_KEY"
```

The provider also recognizes `GEMINI_API_KEY`. If both are set,
`GOOGLE_API_KEY` takes precedence.

The Gemini adapter uses the Google Gen AI Python SDK and schema-constrained
JSON generation. Tests inject fake providers and clients; they do not make
network calls and do not need an API key.

## Cost and privacy

Gemini model access, free-tier eligibility and rate limits are determined by
Google and can vary by project. The configured default model is currently
listed with free standard-tier input and output tokens. Free-tier content may
be used by Google to improve its products. Do not send personal, sensitive,
or confidential complaint details to the free-tier API. Confirm the current
terms and project quota before enabling live generation.

## Validation boundary

The current checks establish structural correctness and that all returned
citation IDs correspond to retrieved passages. They do not mathematically
prove that every generated sentence is entailed by its cited passage.
Semantic faithfulness evaluation, retrieval confidence thresholds and
domain-specific answer evaluation remain required before production use.

## Civic scope boundary

CivicTrack is an independent information assistant. Complaint descriptions
are preparation assistance only. Complaint submission and live tracking
require an authorized integration and are not implemented by this module.
