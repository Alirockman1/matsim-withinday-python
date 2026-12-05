package modechoice.rl.java.utils;

import org.matsim.core.config.ReflectiveConfigGroup;

import java.util.HashMap;
import java.util.Map;


public class CustomConfigGroup extends ReflectiveConfigGroup {
    public static final String GROUP_NAME = "agentModeChoice";
    private static final String WEIGHTS_SET_TYPE = "modelWeights";

    private String outputDirectory;
    private String modelType;
    private String loadCheckpoint = "";
    private int saveInterval = 1;
    private int validationInterval = 1;
    private double discontinuityPenalty = 1.0;
    private double retrievalCostPenalty = 1.5;
    private int filterZoneCount = 0;
    private boolean hasZone = true;
    private boolean hasPreviousMode = false;

    // Optional Strings
    private String TAZFileName = null;
    private String autoEncoderModel = "";

    private double alpha;
    private double gamma;
    private double epsilon;
    private double epsilonDecay;
    private double epsilonMinimum;
    private int trainingCutoffIteration;

    public CustomConfigGroup() {
        super(GROUP_NAME);
    }

    //--- Custom methods ---//
    
    public Map<String, Double> getModelWeights() { 
        Map<String, Double> weights = new HashMap<>();
        
        weights.put("discontinuityPenalty", this.discontinuityPenalty);
        weights.put("retrievalCostPenalty", this.retrievalCostPenalty);
        
        return weights;
    }

    //--- Getters & Setters ---//

    public void setOutputDirectory(String outputDirectory) {
        this.outputDirectory = outputDirectory;
    }

    @StringGetter("modelType")
    public String getModelType() { return modelType; }

    @StringSetter("modelType")
    public void setModelType(String modelType) { this.modelType = modelType; }

    @StringGetter("loadCheckpoint")
    public String getLatestCheckpoint() {return this.loadCheckpoint;}

    @StringSetter("loadCheckpoint")
    public void setLatestCheckpoint(String checkpointString) { this.loadCheckpoint = checkpointString; }

    @StringGetter("alpha")
    public double getAlpha() { return alpha; }

    @StringSetter("alpha")
    public void setAlpha(double alpha) { this.alpha = alpha; }

    @StringGetter("gamma")
    public double getGamma() { return gamma; }

    @StringSetter("gamma")
    public void setGamma(double gamma) { this.gamma = gamma; }

    @StringGetter("epsilon")
    public double getEpsilon() { return epsilon; }

    @StringSetter("epsilon")
    public void setEpsilon(double epsilon) { this.epsilon = epsilon; }

    @StringGetter("epsilonDecay")
    public double getEpsilonDecay() { return epsilonDecay; }

    @StringSetter("epsilonDecay")
    public void setEpsilonDecay(double epsilonDecay) { this.epsilonDecay = epsilonDecay; }

    @StringGetter("epsilonMinimum")
    public double getEpsilonMinimum() { return epsilonMinimum; }

    @StringSetter("epsilonMinimum")
    public void setEpsilonMinimum(double epsilonMinimum) { this.epsilonMinimum = epsilonMinimum; }

    @StringGetter("trainingCutoffIteration")
    public int getTrainingCutoffIteration() { return trainingCutoffIteration; }

    @StringSetter("trainingCutoffIteration")
    public void setTrainingCutoffIteration(int trainingCutoffIteration) { this.trainingCutoffIteration = trainingCutoffIteration; }

    @StringGetter("saveInterval")
    public int getSaveInterval() { return saveInterval; }

    @StringSetter("saveInterval")
    public void setSaveInterval(int saveInterval) { this.saveInterval = saveInterval; }

    @StringGetter("validationInterval")
    public int getValidationInterval() { return validationInterval; }

    @StringSetter("validationInterval")
    public void setValidationInterval(int validationInterval) { this.validationInterval = validationInterval; }

    @StringGetter("discontinuityPenalty")
    public double getDiscontinuityPenalty() { return discontinuityPenalty; }

    @StringSetter("discontinuityPenalty")
    public void setDiscontinuityPenalty(double discontinuityPenalty) { this.discontinuityPenalty = discontinuityPenalty; }

    @StringGetter("retrievalCostPenalty")
    public double getRetrievalCostPenalty() { return retrievalCostPenalty; }

    @StringSetter("retrievalCostPenalty")
    public void setRetrievalCostPenalty(double retrievalCostPenalty) { this.retrievalCostPenalty = retrievalCostPenalty; }

    @StringGetter("TAZFileName")
    public String getTAZFileName() {return TAZFileName;}

    @StringSetter("TAZFileName")
    public void setTAZFileName(String TAZFileName) {this.TAZFileName = TAZFileName; }

    @StringGetter("autoEncoderModel")
    public String getEncoderModel() { return autoEncoderModel; }

    @StringSetter("autoEncoderModel")
    public void setEncoderModel(String autoEncoderModel) { this.autoEncoderModel = autoEncoderModel; }

    @StringGetter("filterZoneCount")
    public int getFilteredZonesCount() { return filterZoneCount; }

    @StringSetter("filterZoneCount")
    public void setFilteredZonesCount(int filterZoneCount) { this.filterZoneCount = filterZoneCount; }

    @StringGetter("hasZone")
    public boolean getFlagHasZone() { return hasZone; }

    @StringSetter("hasZone")
    public void setFlagHasZone(boolean hasZone) { this.hasZone = hasZone; }

    @StringGetter("hasPreviousMode")
    public boolean getFlagHasPreviousMode() { return hasPreviousMode; }

    @StringSetter("hasPreviousMode")
    public void setFlagHasPreviousmode(boolean hasPreviousMode) { this.hasPreviousMode = hasPreviousMode; }

}