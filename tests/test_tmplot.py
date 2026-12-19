import pickle as pkl
import unittest
from pathlib import Path

from ipywidgets import VBox
from numpy import allclose, array, floating, ndarray, random
from tomotopy import LDAModel

from src import tmplot as tm


class TestTmplot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        models_dir = Path(__file__).parent / "models"
        cls.tomotopy_model = LDAModel.load(str(models_dir / "tomotopyLDA.model"))
        try:
            with (models_dir / "gensimLDA.model").open("rb") as file:
                cls.gensim_model = pkl.load(file)
            with (models_dir / "gensimLDA.corpus").open("rb") as file:
                cls.gensim_corpus = pkl.load(file)
        except ModuleNotFoundError:
            cls.gensim_model = None
            cls.gensim_corpus = None
        with (models_dir / "btm_big.pickle").open("rb") as file:
            cls.btm_model_big = pkl.load(file)
        cls.phi = tm.get_phi(cls.tomotopy_model)
        cls.theta = tm.get_theta(cls.tomotopy_model)
        cls._cached_btm_classifier, cls._cached_btm_classifier_docs = cls._fit_btm_classifier()
        cls._cached_btm_plain, cls._cached_btm_plain_docs, cls._cached_btm_plain_docs_vec = cls._fit_btm_plain()

    @staticmethod
    def _btm_docs(seed=0, docs_num=60, doc_len=8):
        rng = random.default_rng(seed)
        vocabs = [[f"{p}{i}" for i in range(10)] for p in "abc"]
        return [" ".join(rng.choice(vocabs[rng.integers(0, 3)], size=doc_len)) for _ in range(docs_num)]

    @classmethod
    def _fit_btm_classifier(cls):
        """A small fitted BTMClassifier.

        The pickled BTM models cannot provide theta: since bitermplus 1.0 the
        document-topic matrix is inferred from documents rather than stored on
        the model, and the pickles do not carry their documents.
        """
        import bitermplus as btmplus

        docs = cls._btm_docs()
        model = btmplus.BTMClassifier(n_topics=3, max_iter=30, random_state=1)
        model.fit(docs)
        return model, docs

    @classmethod
    def _fit_btm_plain(cls):
        """A small fitted plain BTM plus the vectorized documents it needs."""
        import bitermplus as btmplus

        docs = cls._btm_docs(seed=1)
        counts, vocab, _ = btmplus.get_words_freqs(docs)
        docs_vec = btmplus.get_vectorized_docs(docs, vocab)
        model = btmplus.BTM(counts, vocab, seed=1, T=3, M=10, alpha=50 / 3, beta=0.01)
        model.fit(btmplus.get_biterms(docs_vec), iterations=30, verbose=False)
        return model, docs, docs_vec

    def _btm_classifier(self):
        return self._cached_btm_classifier, self._cached_btm_classifier_docs

    def _btm_plain(self):
        return self._cached_btm_plain, self._cached_btm_plain_docs, self._cached_btm_plain_docs_vec

    def _require_gensim(self):
        if self.gensim_model is None:
            self.skipTest("gensim is not installed")

    def test_get_phi(self):
        self._require_gensim()
        phi = tm.get_phi(self.gensim_model)
        self.assertGreater(phi.shape[0], 0)
        self.assertGreater(self.phi.shape[0], 0)
        self.assertEqual(phi.shape[1], 15)
        self.assertEqual(self.phi.shape[1], 15)

    def test_get_theta(self):
        self._require_gensim()
        theta = tm.get_theta(self.gensim_model, self.gensim_corpus)
        self.assertEqual(theta.shape[0], 15)
        self.assertEqual(self.theta.shape[0], 15)
        self.assertGreater(theta.shape[1], 0)
        self.assertGreater(self.theta.shape[1], 0)

    def test_get_top_topic_words(self):
        top_words = tm.get_top_topic_words(self.phi)
        self.assertEqual(top_words.shape[0], 20)
        self.assertEqual(top_words.shape[1], self.phi.shape[1])

    def test_get_top_docs(self):
        docs = tm.get_docs(self.tomotopy_model)
        top_docs = tm.get_top_docs(docs, self.tomotopy_model, self.theta)
        self.assertEqual(top_docs.shape[0], 5)
        self.assertEqual(top_docs.shape[1], self.phi.shape[1])

    def test_get_relevant_terms(self):
        relevant_terms = tm.get_relevant_terms(self.phi, 0)
        self.assertEqual(relevant_terms.size, self.phi.shape[0])
        self.assertGreater(relevant_terms.iloc[0], relevant_terms.iloc[1])

    def test_prepare_coords(self):
        topics_coords = tm.prepare_coords(self.tomotopy_model)
        self.assertTupleEqual(topics_coords.shape, (self.tomotopy_model.k, 5))
        classifier, _ = self._btm_classifier()
        topics_coords = tm.prepare_coords(classifier)
        self.assertTupleEqual(topics_coords.shape, (3, 5))
        plain, _, docs_vec = self._btm_plain()
        topics_coords = tm.prepare_coords(plain, corpus=docs_vec)
        self.assertTupleEqual(topics_coords.shape, (3, 5))

    def test_calc_topics_marg_probs(self):
        topic_marg_prob = tm.calc_topics_marg_probs(self.theta, 0)
        self.assertIsInstance(topic_marg_prob, floating)
        self.assertGreater(topic_marg_prob, 0)
        topics_marg_probs = tm.calc_topics_marg_probs(self.theta)
        self.assertIsInstance(topics_marg_probs, ndarray)
        self.assertEqual(topics_marg_probs.size, self.tomotopy_model.k)
        self.assertEqual(topics_marg_probs.sum(), 1)

    def test_calc_terms_marg_probs(self):
        term_marg_prob = tm.calc_terms_marg_probs(self.phi, tm.calc_topics_marg_probs(self.theta), 0)
        self.assertIsInstance(term_marg_prob, floating)
        self.assertGreater(term_marg_prob, 0)
        terms_marg_probs = tm.calc_terms_marg_probs(self.phi, tm.calc_topics_marg_probs(self.theta))
        self.assertIsInstance(terms_marg_probs, ndarray)
        self.assertEqual(terms_marg_probs.size, self.phi.index.size)

    def test_get_stable_topics(self):
        closest_topics = array([[0, 0, 1, 0], [1, 1, 2, 1], [2, 2, 0, 2]], dtype=int)
        dists = array([[0.0, 0.05, 0.20, 0.10], [0.0, 0.40, 0.50, 0.60], [0.0, 0.02, 0.03, 0.04]])
        stable_topics, stable_dists = tm.get_stable_topics(
            closest_topics,
            dists,
            norm=False,
            inverse=True,
            thres=0.8,
            thres_models=2,
        )
        self.assertListEqual(stable_topics.tolist(), [[0, 0, 1, 0], [2, 2, 0, 2]])
        self.assertTrue(allclose(stable_dists, [[1.0, 0.95, 0.8, 0.9], [1.0, 0.98, 0.97, 0.96]]))

    def test_report(self):
        report = tm.report(self.tomotopy_model, docs=tm.get_docs(self.tomotopy_model), width=250)
        self.assertIsInstance(report, VBox)

    def test_entropy(self):
        entropy = tm.entropy(self.phi.T)
        entropy2 = tm.entropy(self.phi.T, max_probs=True)
        self.assertGreater(entropy, 0)
        self.assertGreater(entropy2, 0)

    # Error handling tests for _helpers.py
    def test_get_theta_gensim_no_corpus(self):
        self._require_gensim()
        # Test error when corpus is not provided for gensim model (line 158)
        with self.assertRaises(ValueError) as context:
            tm.get_theta(self.gensim_model)
        self.assertIn("corpus", str(context.exception).lower())

    def test_get_theta_gensim_empty_corpus(self):
        self._require_gensim()
        # Test error when corpus is empty for gensim model (line 160)
        with self.assertRaises(ValueError) as context:
            tm.get_theta(self.gensim_model, corpus=[])
        self.assertIn("corpus cannot be empty", str(context.exception))

    def test_get_theta_unsupported_model(self):
        # Test error for unsupported model type (line 171)
        class UnsupportedModel:
            pass

        with self.assertRaises(ValueError) as context:
            tm.get_theta(UnsupportedModel())
        self.assertIn("Unsupported model type", str(context.exception))

    def test_get_top_docs_no_model_or_theta(self):
        # Test error when neither model nor theta is provided (line 237)
        docs = tm.get_docs(self.tomotopy_model)
        with self.assertRaises(ValueError) as context:
            tm.get_top_docs(docs)
        self.assertIn("model or a theta matrix", str(context.exception))

    def test_calc_topics_marg_probs_empty_theta(self):
        # Test error for empty theta matrix (line 273)
        import numpy as np

        empty_theta = np.array([])
        with self.assertRaises(ValueError) as context:
            tm.calc_topics_marg_probs(empty_theta)
        self.assertIn("theta matrix cannot be empty", str(context.exception))

    def test_calc_topics_marg_probs_all_zeros(self):
        # Test error for theta matrix with all zeros (line 278)
        import numpy as np

        zero_theta = np.zeros((3, 5))
        with self.assertRaises(ValueError) as context:
            tm.calc_topics_marg_probs(zero_theta)
        self.assertIn("contains all zeros", str(context.exception))

    def test_calc_topics_marg_probs_invalid_topic_id(self):
        # Test error for invalid topic_id (line 283)
        with self.assertRaises(IndexError) as context:
            tm.calc_topics_marg_probs(self.theta, topic_id=999)
        self.assertIn("out of bounds", str(context.exception))

    def test_calc_terms_marg_probs_empty_phi(self):
        # Test error for empty phi matrix (line 313)
        import numpy as np

        empty_phi = np.array([])
        p_t = tm.calc_topics_marg_probs(self.theta)
        with self.assertRaises(ValueError) as context:
            tm.calc_terms_marg_probs(empty_phi, p_t)
        self.assertIn("phi matrix cannot be empty", str(context.exception))

    def test_calc_terms_marg_probs_empty_pt(self):
        # Test error for empty p_t array (line 315)
        import numpy as np

        empty_pt = np.array([])
        with self.assertRaises(ValueError) as context:
            tm.calc_terms_marg_probs(self.phi, empty_pt)
        self.assertIn("p_t array cannot be empty", str(context.exception))

    def test_calc_terms_marg_probs_dimension_mismatch(self):
        # Test error for dimension mismatch (line 317)
        import numpy as np

        wrong_pt = np.array([0.5, 0.5])  # Wrong size
        with self.assertRaises(ValueError) as context:
            tm.calc_terms_marg_probs(self.phi, wrong_pt)
        self.assertIn("phi topics dimension", str(context.exception))

    def test_calc_terms_marg_probs_invalid_word_id(self):
        # Test error for invalid word_id (line 322)
        p_t = tm.calc_topics_marg_probs(self.theta)
        max_word_id = self.phi.shape[0]
        with self.assertRaises(IndexError) as context:
            tm.calc_terms_marg_probs(self.phi, p_t, word_id=max_word_id + 10)
        self.assertIn("word_id", str(context.exception))

    def test_get_salient_terms_empty_matrices(self):
        # Test error for empty phi and theta matrices (line 347)
        import numpy as np

        empty_phi = np.array([])
        empty_theta = np.array([])
        with self.assertRaises(ValueError) as context:
            tm.get_salient_terms(empty_phi, empty_theta)
        self.assertIn("phi and theta matrices cannot be empty", str(context.exception))

    def test_get_salient_terms_dimension_mismatch(self):
        # Test error for dimension mismatch in phi and theta (line 349)
        import numpy as np

        wrong_theta = np.random.rand(10, 5)  # Wrong number of topics
        with self.assertRaises(ValueError) as context:
            tm.get_salient_terms(self.phi, wrong_theta)
        self.assertIn("phi topics dimension", str(context.exception))

    # Tests for _vis.py error handling
    def test_plot_scatter_topics_empty_ndarray(self):
        # Test error for empty ndarray input (lines 133-135)
        import numpy as np

        empty_coords = np.array([])
        with self.assertRaises(ValueError) as context:
            tm.plot_scatter_topics(empty_coords)
        self.assertIn("topics_coords cannot be empty", str(context.exception))

    def test_plot_scatter_topics_empty_dataframe(self):
        # Test error for empty DataFrame input (lines 137-139)
        from pandas import DataFrame

        empty_df = DataFrame()
        with self.assertRaises(ValueError) as context:
            tm.plot_scatter_topics(empty_df)
        self.assertIn("topics_coords DataFrame cannot be empty", str(context.exception))

    def test_plot_terms_empty_dataframe(self):
        # Test error for empty DataFrame input (lines 233-234)
        from pandas import DataFrame

        empty_df = DataFrame()
        with self.assertRaises(ValueError) as context:
            tm.plot_terms(empty_df)
        self.assertIn("terms_probs DataFrame cannot be empty", str(context.exception))

    def test_plot_terms_missing_columns(self):
        # Test error for missing required columns (lines 236-238)
        from pandas import DataFrame

        incomplete_df = DataFrame({"wrong_col": [1, 2, 3]})
        with self.assertRaises(ValueError) as context:
            tm.plot_terms(incomplete_df)
        self.assertIn("Missing required columns", str(context.exception))

    def test_report_gensim_with_corpus(self):
        self._require_gensim()
        # Test report with gensim model and corpus
        theta_gensim = tm.get_theta(self.gensim_model, self.gensim_corpus)
        num_docs = theta_gensim.shape[1]
        docs = [f"doc{i}" for i in range(num_docs)]  # Create appropriate number of docs
        report = tm.report(self.gensim_model, docs=docs, corpus=self.gensim_corpus, width=200)
        self.assertIsInstance(report, VBox)

    # Additional tests for better coverage of edge cases
    def test_get_docs_non_tomotopy_model(self):
        # Any unsupported object should not expose documents.
        result = tm.get_docs(object())
        self.assertIsNone(result)

    def test_get_phi_with_vocabulary(self):
        self._require_gensim()
        # Test get_phi with gensim model and vocabulary (line 85)
        gensim_phi = tm.get_phi(self.gensim_model)
        vocab = ["word" + str(i) for i in range(gensim_phi.shape[0])]
        phi_with_vocab = tm.get_phi(self.gensim_model, vocabulary=vocab)
        self.assertEqual(len(phi_with_vocab.index), len(vocab))
        self.assertListEqual(list(phi_with_vocab.index), vocab)

    def test_get_top_docs_with_specific_topics(self):
        # Test get_top_docs with specific topics selection
        docs = tm.get_docs(self.tomotopy_model)
        specific_topics = [0, 2, 4]
        top_docs = tm.get_top_docs(docs, self.tomotopy_model, self.theta, topics=specific_topics)
        self.assertEqual(top_docs.shape[1], len(specific_topics))

    def test_get_relevant_terms_different_lambda(self):
        # Test get_relevant_terms with different lambda values
        relevant_terms_1 = tm.get_relevant_terms(self.phi, 0, lambda_=0.2)
        relevant_terms_2 = tm.get_relevant_terms(self.phi, 0, lambda_=0.9)
        self.assertEqual(relevant_terms_1.size, self.phi.shape[0])
        self.assertEqual(relevant_terms_2.size, self.phi.shape[0])
        # Results should be different with different lambda values
        self.assertFalse(relevant_terms_1.equals(relevant_terms_2))

    def test_plot_scatter_topics_with_all_options(self):
        topics_coords = tm.prepare_coords(self.tomotopy_model)
        chart = tm.plot_scatter_topics(
            topics_coords,
            topic=1,
            size_col="size",
            label_col="label",
            font_size=15,
            x_kws={"title": "X Axis"},
            y_kws={"title": "Y Axis"},
            chart_kws={"title": "Test Chart"},
            circle_kws={"opacity": 0.5},
            text_kws={"fontSize": 12},
            size_kws={"scale": {"range": [100, 2000]}},
            color_kws={"scale": {"scheme": "viridis"}},
        )
        spec = chart.to_dict()
        self.assertTrue(all(layer["title"] == "Test Chart" for layer in spec["layer"]))
        self.assertEqual(spec["config"]["axis"]["labelFontSize"], 15)
        self.assertEqual(spec["layer"][2]["mark"]["opacity"], 0.5)
        self.assertEqual(spec["layer"][3]["mark"]["fontSize"], 12)
        self.assertEqual(spec["layer"][2]["encoding"]["color"]["scale"]["scheme"], "viridis")
        self.assertEqual(spec["layer"][2]["encoding"]["size"]["scale"]["range"], [100, 2000])

    def test_plot_terms_with_custom_parameters(self):
        terms_probs = tm.calc_terms_probs_ratio(self.phi, 0)
        chart = tm.plot_terms(
            terms_probs,
            font_size=16,
            chart_kws={"width": 400},
            bar_kws={"stroke": "black"},
            x_kws={"title": "Custom X"},
            y_kws={"title": "Custom Y"},
            color_kws={"scale": {"scheme": "set1"}},
        )
        spec = chart.to_dict()
        self.assertEqual(spec["width"], 400)
        self.assertEqual(spec["mark"]["stroke"], "black")
        self.assertEqual(spec["encoding"]["x"]["title"], "Custom X")
        self.assertEqual(spec["encoding"]["y"]["title"], "Custom Y")
        self.assertEqual(spec["encoding"]["color"]["scale"]["scheme"], "set1")
        self.assertEqual(spec["config"]["axis"]["labelFontSize"], 16)

    def test_plot_docs_with_custom_styles(self):
        docs_list = ["Document 1", "Document 2"]
        custom_styles = "<style>table { border: 1px solid black; }</style>"
        html_kws = {"escape": False, "classes": "custom-table"}
        result = tm.plot_docs(docs_list, styles=custom_styles, html_kws=html_kws)
        self.assertIn(custom_styles, result.data)
        self.assertIn('class="dataframe custom-table"', result.data)
        self.assertIn("Document 1", result.data)

    def test_btm_model_functionality(self):
        # phi comes straight off a fitted model, including the older pickles
        phi_btm = tm.get_phi(self.btm_model_big)
        self.assertGreater(phi_btm.shape[0], 0)

        # theta needs documents for a plain BTM since bitermplus 1.0
        plain, _, docs_vec = self._btm_plain()
        theta_btm = tm.get_theta(plain, corpus=docs_vec)
        self.assertTupleEqual(theta_btm.shape, (3, 60))

    def test_btm_theta_requires_a_corpus(self):
        plain, _, _ = self._btm_plain()
        with self.assertRaisesRegex(ValueError, "must be supplied"):
            tm.get_theta(plain)

    def test_btm_classifier_is_recognized(self):
        classifier, _ = self._btm_classifier()
        plain, _, _ = self._btm_plain()
        self.assertTrue(tm._helpers._is_btmplus(classifier))
        self.assertTrue(tm._helpers._is_btm_classifier(classifier))
        # A plain BTM must not take the classifier path, or it would look for
        # document-topic state that bitermplus 1.0 no longer keeps on it.
        self.assertTrue(tm._helpers._is_btmplus(plain))
        self.assertFalse(tm._helpers._is_btm_classifier(plain))
        self.assertFalse(tm._helpers._is_btm_classifier(object()))

    def test_btm_classifier_phi_matches_the_model(self):
        classifier, _ = self._btm_classifier()
        phi = tm.get_phi(classifier)
        # Words x topics, holding the same numbers as the model's T x W matrix.
        self.assertTupleEqual(phi.shape, (len(classifier.feature_names_out_), 3))
        self.assertTrue(allclose(phi.values, classifier.topic_word_matrix_.T))
        # Indexed by the vocabulary, in the model's own order.
        self.assertListEqual(list(phi.index), list(classifier.feature_names_out_))
        # Each topic is a distribution over words, as get_topics_dist requires.
        self.assertTrue(allclose(phi.to_numpy().sum(axis=0), 1.0))

    def test_btm_classifier_theta_matches_the_model(self):
        classifier, docs = self._btm_classifier()
        theta = tm.get_theta(classifier)
        # Topics x documents, transposed from the model's docs x topics matrix.
        self.assertTupleEqual(theta.shape, (3, len(docs)))
        self.assertTrue(allclose(theta.values, classifier.matrix_docs_topics_.T))
        # Each document is a distribution over topics.
        self.assertTrue(allclose(theta.to_numpy().sum(axis=0), 1.0))


if __name__ == "__main__":
    unittest.main()
