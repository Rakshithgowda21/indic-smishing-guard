from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from imblearn.over_sampling import SMOTE
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from src.features.sms_features import HandcraftedSmsExtractor
from src.preprocessing.sanitizer import TextSanitizer


@dataclass
class HybridFeatureFusion:
    """Leak-free feature fusion pipeline tailored for 512 MB RAM inference."""

    word_max_features: int = 12000
    char_max_features: int = 12000
    svd_components: int = 128
    use_smote_in_train: bool = True
    random_state: int = 42

    sanitizer: TextSanitizer = field(default_factory=TextSanitizer)
    sms_extractor: HandcraftedSmsExtractor = field(default_factory=HandcraftedSmsExtractor)

    word_vectorizer: TfidfVectorizer | None = field(default=None, init=False)
    char_vectorizer: TfidfVectorizer | None = field(default=None, init=False)
    svd: TruncatedSVD | None = field(default=None, init=False)
    scaler: MinMaxScaler | None = field(default=None, init=False)
    _fitted: bool = field(default=False, init=False)

    def _sanitize_texts(self, texts: Iterable[str]) -> list[str]:
        return [self.sanitizer.sanitize(t or "") for t in texts]

    def _build_raw_matrix(
        self,
        clean_texts: list[str],
        sender_headers: Iterable[str | None] | None = None,
        fit: bool = False,
    ) -> np.ndarray:
        if fit:
            self.word_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=self.word_max_features,
                sublinear_tf=True,
                dtype=np.float32,
            )
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=self.char_max_features,
                sublinear_tf=True,
                dtype=np.float32,
            )
            X_word = self.word_vectorizer.fit_transform(clean_texts)
            X_char = self.char_vectorizer.fit_transform(clean_texts)
        else:
            if self.word_vectorizer is None or self.char_vectorizer is None:
                raise RuntimeError("HybridFeatureFusion must be fitted before transform.")
            X_word = self.word_vectorizer.transform(clean_texts)
            X_char = self.char_vectorizer.transform(clean_texts)

        X_sms = self.sms_extractor.transform(clean_texts, sender_headers=sender_headers)
        X_fused = hstack([X_word, X_char, X_sms], format="csr")

        n_samples, n_features = X_fused.shape
        n_comp = min(self.svd_components, max(1, n_features - 1), max(1, n_samples - 1))

        if fit:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            X_reduced = self.svd.fit_transform(X_fused)
            self.scaler = MinMaxScaler()
            X_scaled = self.scaler.fit_transform(X_reduced)
            self._fitted = True
        else:
            if self.svd is None or self.scaler is None:
                raise RuntimeError("HybridFeatureFusion reducers not initialized.")
            X_reduced = self.svd.transform(X_fused)
            X_scaled = self.scaler.transform(X_reduced)

        return np.asarray(X_scaled, dtype=np.float32)

    def fit_transform_train(
        self,
        texts: Iterable[str],
        y: np.ndarray,
        sender_headers: Iterable[str | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        clean_texts = self._sanitize_texts(texts)
        X_train = self._build_raw_matrix(clean_texts, sender_headers=sender_headers, fit=True)
        y_arr = np.asarray(y)

        if self.use_smote_in_train and len(X_train) >= 12:
            unique, counts = np.unique(y_arr, return_counts=True)
            min_class = int(counts.min()) if len(unique) > 1 else 0
            if len(unique) > 1 and min_class >= 6:
                k_neighbors = min(5, min_class - 1)
                smote = SMOTE(k_neighbors=k_neighbors, random_state=self.random_state)
                X_train, y_arr = smote.fit_resample(X_train, y_arr)

        return np.asarray(X_train, dtype=np.float32), y_arr

    def transform(
        self,
        texts: Iterable[str],
        sender_headers: Iterable[str | None] | None = None,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit_transform_train before transform.")
        clean_texts = self._sanitize_texts(texts)
        return self._build_raw_matrix(clean_texts, sender_headers=sender_headers, fit=False)