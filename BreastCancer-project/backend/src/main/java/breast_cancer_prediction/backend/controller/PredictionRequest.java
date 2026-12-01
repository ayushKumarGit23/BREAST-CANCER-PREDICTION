package breast_cancer_prediction.backend.controller;

import java.util.List;

public class PredictionRequest {
private List<Double> features;

    public List<Double> getFeatures() {
        return features;
    }

    public void setFeatures(List<Double> features) {
        this.features = features;
    }
}
