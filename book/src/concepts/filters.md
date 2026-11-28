# Payloads and filters

Every document can carry a **payload**: any JSON value, stored with the document and returned with search results on request. A **filter** restricts a search to documents whose payload matches. Filters work the same in vector, keyword and hybrid searches.

## Declaring filterable fields

Filters can only use fields the schema declares **filterable**, each with the kind of value it holds:

| kind | holds | filters |
|---|---|---|
| `keyword` | strings, matched exactly (case matters) | `eq`, `in`, `exists` |
| `integer` | whole numbers that fit in 64 bits | `eq`, `in`, `range`, `exists` |
| `float` | any number | `eq`, `in`, `range`, `exists` |
| `bool` | `true` or `false` | `eq`, `in`, `exists` |

A field name is a path into the payload: `lang` is the top-level key, `meta.public` the key `public` inside the object `meta`. Fields that are not declared are still stored and returned; they just cannot be filtered on. A collection can declare up to 4096 filterable fields.

The examples on this page use this schema and these four products:

```json
{{#include ../../samples/filters/schema.json}}
```

```json
{{#include ../../samples/filters/products.jsonl}}
```

## The filter language

```text
filter := {"eq":     {FIELD: VALUE}}
        | {"in":     {FIELD: [VALUE, ...]}}
        | {"range":  {FIELD: {"gt" | "gte" | "lt" | "lte": NUMBER, ...}}}
        | {"exists": FIELD}
        | {"and":    [filter, ...]}
        | {"or":     [filter, ...]}
        | {"not":    filter}
```

This JSON form is what the HTTP API (`"filter"` in a search), the command line (`--filter`) and the Python bindings take. Each example below shows a filter and the products it matches.

**`eq`**: the field holds this value.

```json
{{#include ../../samples/filters/01-eq.json}}
```

Matches: {{#include ../../samples/filters/01-eq.ids}}

**`in`**: the field holds one of these values.

```json
{{#include ../../samples/filters/02-in.json}}
```

Matches: {{#include ../../samples/filters/02-in.ids}}

**`range`**: the field holds a number within the bounds. `gte` and `lte` include the bound, `gt` and `lt` exclude it; give one bound or two.

```json
{{#include ../../samples/filters/03-range.json}}
```

Matches: {{#include ../../samples/filters/03-range.ids}}

```json
{{#include ../../samples/filters/04-range-int.json}}
```

Matches: {{#include ../../samples/filters/04-range-int.ids}}

**`exists`**: the field holds at least one value of its declared kind. The bookshelf's price is the string `"unknown"`, which is not a number, so for filtering it has no price:

```json
{{#include ../../samples/filters/05-exists.json}}
```

Matches: {{#include ../../samples/filters/05-exists.ids}}

**Lists**: a field holding a list matches when any of its items matches.

```json
{{#include ../../samples/filters/06-list.json}}
```

Matches: {{#include ../../samples/filters/06-list.ids}}

**Nested fields** are reached with a dotted name:

```json
{{#include ../../samples/filters/07-nested.json}}
```

Matches: {{#include ../../samples/filters/07-nested.ids}}

**`not`** matches every document the inner filter does not match, including documents that lack the field entirely (the bookshelf has no `meta` at all):

```json
{{#include ../../samples/filters/08-not.json}}
```

Matches: {{#include ../../samples/filters/08-not.ids}}

**`and`**, **`or`** combine filters, to any depth up to 32 levels. Lighting that is cheap or new, and in stock:

```json
{{#include ../../samples/filters/09-combined.json}}
```

Matches: {{#include ../../samples/filters/09-combined.ids}}

An empty `and` matches every document, an empty `or` (or an empty `in` list) matches none:

```json
{{#include ../../samples/filters/10-and-empty.json}}
```

Matches: {{#include ../../samples/filters/10-and-empty.ids}}

```json
{{#include ../../samples/filters/11-or-empty.json}}
```

Matches: {{#include ../../samples/filters/11-or-empty.ids}}

## Values of the wrong kind

A payload value of the wrong kind never causes an error: for filtering, it is as if the field were missing. The bookshelf's `"unknown"` price above is one example. A filter value of the wrong kind, on the other hand, is a mistake in the query and is refused, as are undeclared fields. The message says exactly where the problem is:

```json
{{#include ../../samples/filters/12-undeclared.json}}
```

{{#include ../../samples/filters/12-undeclared.ids}}

```json
{{#include ../../samples/filters/13-wrong-kind.json}}
```

{{#include ../../samples/filters/13-wrong-kind.ids}}

```json
{{#include ../../samples/filters/14-bad-value.json}}
```

{{#include ../../samples/filters/14-bad-value.ids}}

**Numbers.** An `integer` field holds JSON numbers that are whole, so `7`, `7.0` and `7e0` are all 7 (the bookshelf's stock is written `7.0`), while `7.5` is not an integer and is ignored. A decimal bound on an integer field compares exactly: `{"gt": 2.5}` means 3 or more. A `float` field holds any number; `eq` on it is exact equality, so use a `range` when values come from calculations.

```json
{{#include ../../samples/filters/15-int-from-float.json}}
```

Matches: {{#include ../../samples/filters/15-int-from-float.ids}}

## Filters in Rust

In Rust, build filters with helper functions and combine them with `&` (and), `|` (or) and `!` (not), or parse the JSON form:

```rust,ignore
{{#include ../../../crates/muninn/examples/filters.rs:builders}}
```

```rust,ignore
{{#include ../../../crates/muninn/examples/filters.rs:json}}
```

`Filter::range` takes any Rust range: `range("year", 2020..2030)` is `gte 2020, lt 2030`, `range("price", ..=9.5)` is `lte 9.5`. There are also `Filter::gt`, `gte`, `lt` and `lte`, and `Filter::and` and `Filter::or` for lists.

## Filtering by id

Besides payload filters, a search can be limited to a set of document ids (`"ids": [1, "a2"]` over HTTP, `IdFilter` in Rust). Both can be used together; a document must pass both.

```rust,ignore
{{#include ../../../crates/muninn/examples/filters.rs:ids}}
```

In Rust, `IdFilter::predicate` takes a function of the id instead of a list, and id filters combine with `and`, `or` and `not`.

## Speed

Filters are evaluated with per-field indexes kept next to the data, and applied during the search: an index skips documents that do not match instead of finding top results first and dropping some of them afterwards. So a filtered search returns `k` results whenever `k` documents match, however few they are. In our measurements on one million documents, one condition takes between 2 and 80 microseconds to evaluate, and three combined conditions at most about 0.2 milliseconds. When a filter matches only a small part of a collection, vector search compares exactly the matching documents, which is faster than walking the graph and returns the true nearest matches.
