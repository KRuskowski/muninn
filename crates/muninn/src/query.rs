//! Search requests.

use muninn_filter::Filter;

use crate::idfilter::IdFilter;

/// How a hybrid query combines its vector and text results. More
/// methods may be added in minor versions, so a `match` needs a catch-all
/// arm.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Fusion {
  /// Reciprocal-rank fusion: a document scores `sum 1 / (k + rank)` over
  /// the result lists it appears in (rank 1 is the best). Ignores score
  /// scales entirely, so it needs no tuning. The usual `k` is 60.
  Rrf {
    /// Rank offset; larger values flatten the advantage of top ranks.
    k: u32,
  },
  /// Weighted sum of normalised scores. Each list's scores are min-max
  /// normalised over the candidates it returned: the best becomes 1, the
  /// worst 0 (all 1 if they are equal). A document missing from a list
  /// gets 0 for it. The fused score is
  /// `vector * norm_vector + text * norm_text`.
  Weighted {
    /// Weight of the vector similarity.
    vector: f32,
    /// Weight of the BM25 score.
    text: f32,
  },
}

impl Default for Fusion {
  fn default() -> Self {
    Self::Rrf { k: 60 }
  }
}

/// A search request: vector, text, or both (hybrid).
///
/// ```
/// use muninn::{Filter, Fusion, Query};
/// let q = Query::hybrid(vec![0.1, 0.2], "rust database")
///   .k(10)
///   .filter(Filter::eq("lang", "en") & Filter::range("year", 2020..))
///   .fusion(Fusion::Rrf { k: 60 })
///   .with_payload(true);
/// # let _ = q;
/// ```
#[derive(Clone, Debug)]
pub struct Query {
  pub(crate) vector: Option<Vec<f32>>,
  pub(crate) text: Option<String>,
  pub(crate) text_fields: Option<Vec<String>>,
  /// Per-field multipliers of the BM25 score.
  pub(crate) boosts: Vec<(String, f32)>,
  pub(crate) k: usize,
  pub(crate) ef: usize,
  pub(crate) rerank: usize,
  pub(crate) candidates: usize,
  pub(crate) filter: Option<Filter>,
  pub(crate) id_filter: Option<IdFilter>,
  pub(crate) fusion: Fusion,
  pub(crate) with_payload: bool,
}

impl Query {
  fn new(vector: Option<Vec<f32>>, text: Option<String>) -> Self {
    Self {
      vector,
      text,
      text_fields: None,
      boosts: Vec::new(),
      k: 10,
      ef: 0,
      rerank: 0,
      candidates: 0,
      filter: None,
      id_filter: None,
      fusion: Fusion::default(),
      with_payload: false,
    }
  }

  /// Nearest neighbours of `v`.
  pub fn vector(v: impl Into<Vec<f32>>) -> Self {
    Self::new(Some(v.into()), None)
  }

  /// Best BM25 matches for `q` (any of its words), over every text field
  /// unless [`Query::fields`] narrows it. With several fields a document
  /// scores its best field's BM25.
  pub fn text(q: impl Into<String>) -> Self {
    Self::new(None, Some(q.into()))
  }

  /// Both, fused (see [`Fusion`]).
  pub fn hybrid(v: impl Into<Vec<f32>>, q: impl Into<String>) -> Self {
    Self::new(Some(v.into()), Some(q.into()))
  }

  /// Number of results (default 10).
  pub fn k(mut self, k: usize) -> Self {
    self.k = k;
    self
  }

  /// HNSW candidate-list size (default: the index's, 64); larger is more
  /// accurate and slower.
  pub fn ef(mut self, ef: usize) -> Self {
    self.ef = ef;
    self
  }

  /// Quantised candidates re-scored exactly (default: 4k for SQ8, 16k for
  /// binary).
  pub fn rerank(mut self, n: usize) -> Self {
    self.rerank = n;
    self
  }

  /// For hybrid queries, how many candidates each side retrieves before
  /// fusion (default `max(4 k, 40)`).
  pub fn candidates(mut self, n: usize) -> Self {
    self.candidates = n;
    self
  }

  /// Searches only these text fields.
  pub fn fields<S: Into<String>>(
    mut self,
    fields: impl IntoIterator<Item = S>,
  ) -> Self {
    self.text_fields = Some(fields.into_iter().map(Into::into).collect());
    self
  }

  /// Multiplies the BM25 score of text field `field` by `weight` (a
  /// positive number; default 1) before each document's best field is
  /// chosen, so a match in a title can count more than one in a body.
  /// Setting a field again replaces its weight. Naming a field the
  /// collection does not have fails the search with `InvalidArgument`.
  pub fn boost(mut self, field: impl Into<String>, weight: f32) -> Self {
    let field = field.into();
    self.boosts.retain(|(f, _)| *f != field);
    self.boosts.push((field, weight));
    self
  }

  /// The boost of `field` (1 unless set).
  pub(crate) fn boost_of(&self, field: &str) -> f32 {
    self
      .boosts
      .iter()
      .find(|(f, _)| f == field)
      .map_or(1.0, |(_, w)| *w)
  }

  /// Only returns documents whose payload matches `f`. Fields must be
  /// declared filterable in the schema; otherwise the search fails with
  /// `InvalidArgument`. Build filters with the [`Filter`] helpers or parse
  /// the JSON form with [`Filter::from_json`].
  pub fn filter(mut self, f: Filter) -> Self {
    self.filter = Some(f);
    self
  }

  /// Only returns documents whose id matches `f` (in addition to any
  /// payload filter).
  pub fn id_filter(mut self, f: IdFilter) -> Self {
    self.id_filter = Some(f);
    self
  }

  /// Sets the fusion for hybrid queries.
  pub fn fusion(mut self, f: Fusion) -> Self {
    self.fusion = f;
    self
  }

  /// Returns each hit's payload.
  pub fn with_payload(mut self, on: bool) -> Self {
    self.with_payload = on;
    self
  }

  /// Candidates per side for a hybrid query.
  pub(crate) fn side_k(&self) -> usize {
    if self.vector.is_some() && self.text.is_some() {
      match self.candidates {
        0 => (self.k.saturating_mul(4)).max(40),
        n => n.max(self.k),
      }
    } else {
      self.k
    }
  }
}
