package org.matsim.withinday.utils;

import java.util.Collection;
import java.util.HashSet;

import org.matsim.api.core.v01.Id;
import org.matsim.api.core.v01.population.Person;
import org.matsim.core.config.ReflectiveConfigGroup;

public class WithinDayConfigGroup extends ReflectiveConfigGroup {
    public static final String GROUP_NAME = "withinday";

    private static String externalModelFileName = "";
    private static String dataset = "train";
    private static String modes;
    private static String tourModesList;

    private int agentsPerIteration = 1;
    private String trainAgentIDList = "";
    private double samplingPercentage = 1.0;
    private long splitSeed = -1; 

    private String replanner = "default";
    private String observer = "default";

    public WithinDayConfigGroup() {
        super(GROUP_NAME);
    }

    public Collection<Id<Person>> getAgentIdsAsCollection() {
        Collection<Id<Person>> ids = new HashSet<>();
        
        // Get the original string
        String rawList = this.trainAgentIDList; 

        if (rawList != null && !rawList.isEmpty()) {
            // Split by comma
            String[] parts = rawList.split(",");
            for (String part : parts) {
                // Trim whitespace and create the ID
                String cleanId = part.trim();
                if (!cleanId.isEmpty()) {
                    ids.add(Id.createPersonId(cleanId));
                }
            }
        }
        return ids;
    }

    @StringGetter("externalModelFileName")
    public static String getExternalModelFileName() { return externalModelFileName; }

    @StringSetter("externalModelFileName")
    public static void setExternalModelFileName(String modelFileName) { externalModelFileName = modelFileName; }

    @StringGetter("dataset")
    public static String getDataSetType() { return dataset;}

    @StringSetter("dataset")
    public void setDataSetType(String dataSetType) { dataset = dataSetType; }

    @StringGetter("agentsPerIteration")
    public int getAgentsPerIteration() { return agentsPerIteration; }

    @StringSetter("agentsPerIteration")
    public void setAgentsPerIteration(int agentsPerIteration) { this.agentsPerIteration = agentsPerIteration; }

    @StringGetter("trainAgentIDList")
    public String getTrainAgentIDList() { return trainAgentIDList; }

    @StringSetter("trainAgentIDList")
    public void setTrainAgentIDList(String trainAgentIDList) { this.trainAgentIDList = trainAgentIDList;}

    @StringGetter("samplingPercentage")
    public double getSamplingPercentage() { return samplingPercentage; }

    @StringSetter("samplingPercentage")
    public void setSamplingPercentage(double samplingPercentage) { this.samplingPercentage = samplingPercentage; }

    @StringGetter("splitSeed")
    public long getSplitSeed() { return splitSeed; }

    @StringSetter("splitSeed")
    public void setSplitSeed(long splitSeed) { this.splitSeed = splitSeed; }

    @StringGetter("modes")
    public static String getModes() { return modes; }

    @StringSetter("modes")
    public void setModes(String modes) { this.modes = modes; }  

    @StringGetter("tourBasedModes")
    public static String getTourBasedModes() { return tourModesList; }

    @StringSetter("tourBasedModes")
    public void setTourBasedModes(String modeList) { this.tourModesList = modeList; }

    @StringGetter("replanner")
    public String getReplanner() { return replanner; }

    @StringSetter("replanner")
    public void setReplanner(String replanner) { this.replanner = replanner; }

    @StringGetter("observer")
    public String getObserver() { return observer; }

    @StringSetter("observer")
    public void setObserver(String observer) { this.observer = observer; }
}