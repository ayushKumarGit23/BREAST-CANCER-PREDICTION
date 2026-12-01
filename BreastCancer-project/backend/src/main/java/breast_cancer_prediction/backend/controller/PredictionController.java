package breast_cancer_prediction.backend.controller;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

import breast_cancer_prediction.backend.service.PredictionService;


import java.util.Map;

@RestController
@RequestMapping("/api")
public class PredictionController {

    @Autowired
    private PredictionService predictionService;

    @PostMapping("/predict")
    public Map<String, String> predict(@RequestBody PredictionRequest request) {

        
        String result = predictionService.predict(request.getFeatures());

        return Map.of("prediction", result);
    }

    @GetMapping("/test")
    public String test() {
        return "Working";
    }
}