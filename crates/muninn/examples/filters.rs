// Filters: restricting a search to documents whose payload matches,
// written with the builder helpers or as JSON, and restricting it by id.
//
//   cargo run -p muninn-db --example filters
//
// The user guide (book/) shows parts of this file.

use muninn::{
  Collection, Database, Document, Error, FieldSpec, Filter, IdFilter, Metric,
  Options, Query, Schema, VectorField,
};
use serde_json::json;

/// The ids of every document matching `filter`, sorted.
fn matching(c: &Collection, filter: Filter) -> muninn::Result<Vec<String>> {
  // A vector query with a large k returns every matching document.
  let q = Query::vector([1.0, 0.0]).k(100).filter(filter);
  let mut ids: Vec<String> = c
    .search(&q)?
    .into_iter()
    .map(|h| match h.id {
      muninn::Id::Str(s) => s,
      muninn::Id::U64(n) => n.to_string(),
    })
    .collect();
  ids.sort();
  Ok(ids)
}

fn main() -> muninn::Result<()> {
  let db = Database::open("filters-data", Options::default())?;
  if db.list_collections()?.iter().any(|name| name == "products") {
    db.drop_collection("products")?;
  }
  // ANCHOR: schema
  // Filters can only use fields declared filterable, each with a kind.
  let products = db.create_collection(
    "products",
    Schema::vector(VectorField::flat(2, Metric::Cosine))
      .with_filterable(FieldSpec::keyword("category"))
      .with_filterable(FieldSpec::float("price"))
      .with_filterable(FieldSpec::integer("stock"))
      .with_filterable(FieldSpec::keyword("tags"))
      .with_filterable(FieldSpec::boolean("meta.public")),
  )?;
  // ANCHOR_END: schema
  // ANCHOR: docs
  let p =
    |id: &str, payload| Document::new(id).vector([1.0, 0.5]).payload(payload);
  products.upsert(&[
    p("desk-lamp", json!({"category": "lighting", "price": 39.9, "stock": 12,
                          "tags": ["sale", "led"], "meta": {"public": true}})),
    p("floor-lamp", json!({"category": "lighting", "price": 89.0, "stock": 0,
                           "tags": ["new"], "meta": {"public": true}})),
    p("office-chair", json!({"category": "furniture", "price": 149.0,
                             "stock": 3, "tags": [], "meta": {"public": false}})),
    p("bookshelf", json!({"category": "furniture", "price": "unknown",
                          "stock": 7})),
  ])?;
  // ANCHOR_END: docs

  // ANCHOR: builders
  // Equality, ranges, lists of values and presence, combined with
  // & (and), | (or) and ! (not).
  let cheap_lights =
    Filter::eq("category", "lighting") & Filter::range("price", ..50.0);
  assert_eq!(matching(&products, cheap_lights)?, ["desk-lamp"]);

  let in_stock = Filter::gt("stock", 0);
  assert_eq!(
    matching(&products, in_stock)?,
    ["bookshelf", "desk-lamp", "office-chair"]
  );

  // A list field matches when any of its items matches.
  let promoted = Filter::is_in("tags", ["sale", "new"]);
  assert_eq!(matching(&products, promoted)?, ["desk-lamp", "floor-lamp"]);

  // Nested fields are reached with a dotted name.
  let hidden = !Filter::eq("meta.public", true);
  assert_eq!(matching(&products, hidden)?, ["bookshelf", "office-chair"]);

  // "unknown" is not a number, so the bookshelf has no price at all.
  let priced = Filter::exists("price");
  assert_eq!(
    matching(&products, priced)?,
    ["desk-lamp", "floor-lamp", "office-chair"]
  );
  // ANCHOR_END: builders

  // ANCHOR: json
  // The same language as JSON, as the HTTP API and the CLI take it.
  let f = Filter::parse(
    r#"{"or": [{"eq": {"category": "furniture"}},
               {"range": {"price": {"gte": 80, "lt": 100}}}]}"#,
  )?;
  assert_eq!(
    matching(&products, f.clone())?,
    ["bookshelf", "floor-lamp", "office-chair"]
  );
  println!("{}", f.to_json()?);
  // ANCHOR_END: json

  // ANCHOR: errors
  // Undeclared fields and values of the wrong kind are refused.
  let err = matching(&products, Filter::eq("colour", "red")).unwrap_err();
  assert!(matches!(err, Error::InvalidArgument(_)));
  println!("{err}");
  let err = matching(&products, Filter::eq("stock", "many")).unwrap_err();
  println!("{err}");
  // ANCHOR_END: errors

  // ANCHOR: ids
  // Restricting a search to some ids; combines with a payload filter.
  let q = Query::vector([1.0, 0.0])
    .id_filter(IdFilter::ids(["desk-lamp", "office-chair"]))
    .filter(Filter::eq("category", "lighting"));
  let hits = products.search(&q)?;
  assert_eq!(hits.len(), 1);
  assert_eq!(hits[0].id, "desk-lamp".into());
  // ANCHOR_END: ids
  println!("all filters matched as expected");
  Ok(())
}
