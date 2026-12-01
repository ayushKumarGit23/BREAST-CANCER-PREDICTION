package breast_cancer_prediction.backend.service;


import org.springframework.stereotype.Service;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

@Service 
public class PredictionService {

     public String predict(List<Double> input) {
        try {
            Path script = findPredictionScript();
            Path projectRoot = script.getParent().getParent();
            List<String> command = new java.util.ArrayList<>(List.of("python", script.toString()));

            for (Double val : input) {
                command.add(String.valueOf(val));
            }

            ProcessBuilder pb = new ProcessBuilder(command);
            // predict.py loads model.pkl and scaler.pkl from the project root.
            pb.directory(projectRoot.toFile());
            pb.redirectErrorStream(true);
            Process process = pb.start();

            String output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8).trim();
            int exitCode = process.waitFor();

            if (exitCode != 0) {
                return "Error: Python prediction failed: " + output;
            }

            String result = output.lines()
                    .filter(line -> !line.isBlank())
                    .reduce((first, last) -> last)
                    .orElse("");

            if ("1".equals(result)) {
                return "Malignant";
            } else if ("0".equals(result)) {
                return "Benign";
            } else {
                return "Error: Unexpected Python output: " + output;
            }

        } catch (Exception e) {
            e.printStackTrace();
            return "Error: " + e.getMessage();
        }
    }

    private Path findPredictionScript() {
        Path directory = Paths.get(System.getProperty("user.dir")).toAbsolutePath().normalize();

        while (directory != null) {
            Path script = directory.resolve("ml-model").resolve("predict.py");
            if (Files.isRegularFile(script)) {
                return script;
            }
            directory = directory.getParent();
        }

        throw new IllegalStateException("Could not find ml-model/predict.py");
    }

}
