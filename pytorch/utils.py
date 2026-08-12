import numpy as np
from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
import sklearn
from scipy import interpolate

def ROC(labels, scores, thresholds=None):
    """
    Compute TPR, FPR, and thresholds across a range of distance/similarity thresholds.
    """
    if thresholds is None:
        thresholds = np.arange(0, 4, 0.01)
    nrof_thresholds = len(thresholds)
    tprs = np.zeros(nrof_thresholds)
    fprs = np.zeros(nrof_thresholds)
    for idx, threshold in enumerate(thresholds):
        tprs[idx], fprs[idx], _ = calculate_accuracy(threshold, scores, labels)
    return tprs, fprs, thresholds

def TPR_FPR(labels, scores, fpr_target=1e-3):
    """
    Find True Positive Rate at a target False Positive Rate.
    """
    thresholds = np.arange(0, 4, 0.001)
    far_train = np.zeros(len(thresholds))
    val_train = np.zeros(len(thresholds))
    for idx, threshold in enumerate(thresholds):
        val_train[idx], far_train[idx] = calculate_val_far(threshold, scores, labels)
    
    if np.max(far_train) >= fpr_target:
        far_unique, unique_indices = np.unique(far_train, return_index=True)
        f = interpolate.interp1d(far_unique, thresholds[unique_indices], kind='slinear')
        best_thresh = f(fpr_target)
        tpr, fpr = calculate_val_far(best_thresh, scores, labels)
        return tpr, fpr, best_thresh
    return 0.0, 0.0, 0.0

def accuracy(labels, scores, threshold=None):
    """
    Compute accuracy over scores for a given threshold or best threshold.
    """
    if threshold is None:
        thresholds = np.arange(0, 4, 0.01)
        accs = [calculate_accuracy(t, scores, labels)[2] for t in thresholds]
        best_idx = np.argmax(accs)
        return accs[best_idx], thresholds[best_idx]
    _, _, acc = calculate_accuracy(threshold, scores, labels)
    return acc, threshold

def EER(labels, scores):
    """
    Find Equal Error Rate where FPR = 1 - TPR (or FPR = FNR).
    """
    thresholds = np.arange(0, 4, 0.001)
    fnrs = []
    fprs = []
    for t in thresholds:
        tpr, fpr, _ = calculate_accuracy(t, scores, labels)
        fnrs.append(1.0 - tpr)
        fprs.append(fpr)
    fnrs = np.array(fnrs)
    fprs = np.array(fprs)
    eer_idx = np.nanargmin(np.abs(fnrs - fprs))
    eer = (fnrs[eer_idx] + fprs[eer_idx]) / 2.0
    return eer, thresholds[eer_idx]

def calculate_roc(thresholds, embeddings1, embeddings2, actual_issame, nrof_folds=10, pca=0):
    assert (embeddings1.shape[0] == embeddings2.shape[0])
    assert (embeddings1.shape[1] == embeddings2.shape[1])
    nrof_pairs = min(len(actual_issame), embeddings1.shape[0])
    nrof_thresholds = len(thresholds)
    k_fold = KFold(n_splits=nrof_folds, shuffle=False)

    tprs = np.zeros((nrof_folds, nrof_thresholds))
    fprs = np.zeros((nrof_folds, nrof_thresholds))
    accuracy_arr = np.zeros((nrof_folds))
    best_thresholds = np.zeros((nrof_folds))
    indices = np.arange(nrof_pairs)
    dist = None

    if pca == 0:
        diff = np.subtract(embeddings1, embeddings2)
        dist = np.sum(np.square(diff), 1)

    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        if pca > 0:
            embed1_train = embeddings1[train_set]
            embed2_train = embeddings2[train_set]
            _embed_train = np.concatenate((embed1_train, embed2_train), axis=0)
            pca_model = PCA(n_components=pca)
            pca_model.fit(_embed_train)
            embed1 = pca_model.transform(embeddings1)
            embed2 = pca_model.transform(embeddings2)
            embed1 = sklearn.preprocessing.normalize(embed1)
            embed2 = sklearn.preprocessing.normalize(embed2)
            diff = np.subtract(embed1, embed2)
            dist = np.sum(np.square(diff), 1)

        acc_train = np.zeros((nrof_thresholds))
        for threshold_idx, threshold in enumerate(thresholds):
            _, _, acc_train[threshold_idx] = calculate_accuracy(threshold, dist[train_set], actual_issame[train_set])
        best_threshold_index = np.argmax(acc_train)
        best_thresholds[fold_idx] = thresholds[best_threshold_index]
        for threshold_idx, threshold in enumerate(thresholds):
            tprs[fold_idx, threshold_idx], fprs[fold_idx, threshold_idx], _ = calculate_accuracy(threshold,
                                                                                                 dist[test_set],
                                                                                                 actual_issame[test_set])
        _, _, accuracy_arr[fold_idx] = calculate_accuracy(thresholds[best_threshold_index], dist[test_set],
                                                      actual_issame[test_set])

    tpr = np.mean(tprs, 0)
    fpr = np.mean(fprs, 0)
    return tpr, fpr, accuracy_arr, best_thresholds

def calculate_roc_train_test(thresholds, embeddings1, embeddings2, actual_issame, train_set, test_set, pca=0):
    assert (embeddings1.shape[0] == embeddings2.shape[0])
    assert (embeddings1.shape[1] == embeddings2.shape[1])
    nrof_thresholds = len(thresholds)

    tprs = np.zeros(nrof_thresholds)
    fprs = np.zeros(nrof_thresholds)
    dist = None

    if pca == 0:
        diff = np.subtract(embeddings1, embeddings2)
        dist = np.sum(np.square(diff), 1)

    if pca > 0:
        embed1_train = embeddings1[train_set]
        embed2_train = embeddings2[train_set]
        _embed_train = np.concatenate((embed1_train, embed2_train), axis=0)
        pca_model = PCA(n_components=pca)
        pca_model.fit(_embed_train)
        embed1 = pca_model.transform(embeddings1)
        embed2 = pca_model.transform(embeddings2)
        embed1 = sklearn.preprocessing.normalize(embed1)
        embed2 = sklearn.preprocessing.normalize(embed2)
        diff = np.subtract(embed1, embed2)
        dist = np.sum(np.square(diff), 1)

    acc_train = np.zeros(nrof_thresholds)
    for threshold_idx, threshold in enumerate(thresholds):
        _, _, acc_train[threshold_idx] = calculate_accuracy(threshold, dist[train_set], actual_issame[train_set])
    best_threshold_index = np.argmax(acc_train)
    best_threshold = thresholds[best_threshold_index]
    for threshold_idx, threshold in enumerate(thresholds):
        tprs[threshold_idx], fprs[threshold_idx], _ = calculate_accuracy(threshold, dist[test_set], actual_issame[test_set])
    _, _, acc = calculate_accuracy(thresholds[best_threshold_index], dist[test_set], actual_issame[test_set])

    tpr = np.mean(tprs, 0)
    fpr = np.mean(fprs, 0)
    return tpr, fpr, acc, best_threshold

def calculate_accuracy(threshold, dist, actual_issame):
    predict_issame = np.less(dist, threshold)
    tp = np.sum(np.logical_and(predict_issame, actual_issame))
    fp = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    tn = np.sum(np.logical_and(np.logical_not(predict_issame), np.logical_not(actual_issame)))
    fn = np.sum(np.logical_and(np.logical_not(predict_issame), actual_issame))

    tpr = 0 if (tp + fn == 0) else float(tp) / float(tp + fn)
    fpr = 0 if (fp + tn == 0) else float(fp) / float(fp + tn)
    acc = float(tp + tn) / dist.size
    return tpr, fpr, acc

def calculate_val(thresholds, embeddings1, embeddings2, actual_issame, far_target, nrof_folds=10):
    assert (embeddings1.shape[0] == embeddings2.shape[0])
    assert (embeddings1.shape[1] == embeddings2.shape[1])
    nrof_pairs = min(len(actual_issame), embeddings1.shape[0])
    nrof_thresholds = len(thresholds)
    k_fold = KFold(n_splits=nrof_folds, shuffle=False)

    val = np.zeros(nrof_folds)
    far = np.zeros(nrof_folds)

    diff = np.subtract(embeddings1, embeddings2)
    dist = np.sum(np.square(diff), 1)
    indices = np.arange(nrof_pairs)
    thresholds2 = []

    for fold_idx, (train_set, test_set) in enumerate(k_fold.split(indices)):
        far_train = np.zeros(nrof_thresholds)
        for threshold_idx, threshold in enumerate(thresholds):
            _, far_train[threshold_idx] = calculate_val_far(threshold, dist[train_set], actual_issame[train_set])
        if np.max(far_train) >= far_target:
            far_train, idx = np.unique(far_train, return_index=True)
            f = interpolate.interp1d(far_train, thresholds[idx], kind='slinear')
            threshold = f(far_target)
        else:
            threshold = 0.0
        thresholds2.append(threshold)
        val[fold_idx], far[fold_idx] = calculate_val_far(threshold, dist[test_set], actual_issame[test_set])

    val_mean = np.mean(val)
    far_mean = np.mean(far)
    val_std = np.std(val)
    return val_mean, val_std, far_mean, np.mean(thresholds2)

def calculate_val_far(threshold, dist, actual_issame):
    predict_issame = np.less(dist, threshold)
    true_accept = np.sum(np.logical_and(predict_issame, actual_issame))
    false_accept = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    n_same = np.sum(actual_issame)
    n_diff = np.sum(np.logical_not(actual_issame))
    val = float(true_accept) / float(n_same)
    far = float(false_accept) / float(n_diff)
    return val, far

def evaluate(embeddings1, embeddings2, actual_issame, nrof_folds=10, pca=0):
    thresholds = np.arange(0, 4, 0.01)
    tpr, fpr, acc, best_thresholds = calculate_roc(thresholds, embeddings1, embeddings2,
                                                    np.asarray(actual_issame), nrof_folds=nrof_folds, pca=pca)
    return tpr, fpr, acc, best_thresholds