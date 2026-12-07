from sklearn.metrics import accuracy_score, log_loss

def evaluate_on_test(X_test, y_test, pre_mask, post_mask, model, name):
    probs = model.predict_proba(X_test)[:, 1] #Probability that the models predicts T1
    preds = model.predict(X_test) #Binary prediction (0 or 1)
    
    return {
        "Model": name,
        "Overall LogLoss": log_loss(y_test, probs),
        "Pre-200ms LogLoss": log_loss(y_test[pre_mask], probs[pre_mask]),
        "Post-200ms LogLoss": log_loss(y_test[post_mask], probs[post_mask]),
        "Overall Acc": accuracy_score(y_test, preds),
        "Pre-200ms Acc": accuracy_score(y_test[pre_mask], preds[pre_mask]),
        "Post-200ms Acc": accuracy_score(y_test[post_mask], preds[post_mask]),
    }