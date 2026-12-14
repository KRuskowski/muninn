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

impl Fusion {
  /// Combines the hits of two separate searches, a vector search and a
  /// text search, the way a hybrid [`Query`] combines its two sides. Use
  /// it to fuse searches that one query cannot run together, for example
  /// over two collections or two databases.
  ///
  /// - Hits are matched by id: a hit in both lists is one document, with
  ///   `vector_score` from the first list and `text_score` from the
  ///   second. Each list must be best first, as searches return it; a
  ///   hit's [`crate::SearchHit::score`] is taken as that side's score.
  ///   An id listed twice in one list counts at its first place.
  /// - Returns at most `k` hits, best first, each with the payload of its
  ///   first hit (vector list first) that carries one.
  /// - Equal fused scores keep the order in which documents first appear,
  ///   reading the vector list and then the text list.
  ///
  /// To get what a hybrid query over one collection would return, search
  /// each side with `k` = [`Query::hybrid_candidates`]`(k)` (or the
  /// [`Query::candidates`] the hybrid query sets): fusion sees exactly
  /// the same candidates then, and the same documents come back with the
  /// same scores. Only documents with equal fused scores may come in
  /// another order, since a hybrid query breaks those ties by write
  /// order, which separate hits do not carry.
  pub fn fuse(
    &self,
    vector_hits: &[crate::SearchHit],
    text_hits: &[crate::SearchHit],
    k: usize,
  ) -> Vec<crate::SearchHit> {
    crate::search::fuse_hits(vector_hits, text_hits, *self, k)
  }
}

/// A search request: by vector, by keywords, by the meaning of text (in
/// a collection with an embedding model), or by a vector and keywords
/// at once (hybrid).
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
  /// Text whose embedding is the vector (with the query prefix).
  pub(crate) embed: Option<String>,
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
      embed: None,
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

  /// Documents whose meaning is closest to `q`: a vector search with the
  /// embedding of `q` (the model's query prefix put in front), in a
  /// collection with an embedding model ([`crate::Embedding`]). Fails
  /// with `InvalidArgument` in other collections.
  pub fn semantic(q: impl Into<String>) -> Self {
    let mut s = Self::new(None, None);
    s.embed = Some(q.into());
    s
  }

  /// Keywords and meaning at once from one string: a hybrid query whose
  /// text side searches the words of `q` (BM25) and whose vector side is
  /// the embedding of `q`, as [`Query::semantic`]. The usual way to
  /// search a collection with an embedding model.
  pub fn hybrid_text(q: impl Into<String>) -> Self {
    let q = q.into();
    let mut s = Self::new(None, Some(q.clone()));
    s.embed = Some(q);
    s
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
  /// fusion (default [`Query::hybrid_candidates`]`(k)`, at least `k`).
  pub fn candidates(mut self, n: usize) -> Self {
    self.candidates = n;
    self
  }

  /// How many candidates each side of a hybrid query for `k` results
  /// retrieves by default: `max(4 k, 40)`. Search each side this deep
  /// before [`Fusion::fuse`] to fuse as a hybrid query does.
  pub const fn hybrid_candidates(k: usize) -> usize {
    let n = k.saturating_mul(4);
    if n > 40 { n } else { 40 }
  }

  /// The largest weight [`Query::boost`] accepts.
  pub const MAX_BOOST: f32 = 1e6;

  /// Searches only these text fields.
  pub fn fields<S: Into<String>>(
    mut self,
    fields: impl IntoIterator<Item = S>,
  ) -> Self {
    self.text_fields = Some(fields.into_iter().map(Into::into).collect());
    self
  }

  /// Multiplies the BM25 score of text field `field` by `weight` before
  /// each document's best field is chosen, so a match in a title can
  /// count more than one in a body (default 1 for every field). Setting a
  /// field again replaces its weight.
  ///
  /// The search fails with `InvalidArgument` if `weight` is not a number
  /// above 0 and at most [`Query::MAX_BOOST`], if `field` is not a text
  /// field of the collection, or if the query does not search it: a
  /// query without text, or one whose [`Query::fields`] leave it out.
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
    if (self.vector.is_some() || self.embed.is_some()) && self.text.is_some() {
      match self.candidates {
        0 => Query::hybrid_candidates(self.k),
        n => n.max(self.k),
      }
    } else {
      self.k
    }
  }
}
