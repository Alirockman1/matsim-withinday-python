package org.matsim.withinday.core;

import java.io.IOException;
import java.net.URL;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import org.matsim.api.core.v01.Scenario;
import org.matsim.api.core.v01.population.Person;
import org.matsim.api.core.v01.population.Plan;
import org.matsim.core.config.ConfigGroup;
import org.matsim.core.mobsim.framework.MobsimAgent;
import org.matsim.core.mobsim.qsim.agents.WithinDayAgentUtils;
import org.matsim.withinday.utils.AgentFilterListReader;
import org.matsim.withinday.utils.WithinDayConfigGroup;

import com.google.inject.Inject;

import org.matsim.api.core.v01.Id;

/**
 * <h2>AgentSelector Component Description</h2>
 * <p>
 * The {@code AgentSelector} is a core orchestrator class responsible for managing 
 * agent participation, initialization, and tracking in multi-agent scenario simulations. 
 * It bridges MATSim's large-scale population with external bridge protocols by performing 
 * a structured, two-tier sampling and tracking strategy:
 * </p>
 * 
 * <h3>Key Architectural Responsibilities:</h3>
 * <ol>
 *   <li><strong>Tier-1 Simulation Subspace Filtering:</strong> Establishes a master pool of eligible 
 *       special agents at simulation startup. It prioritizes the user-defined {@code agentFilterList}
 *       (a csv file with train and test agents, or a simple id list used for both) or falls back to a
 *       deterministic percentage sample of the total population (defaulting to 10%).</li>
 *   <li><strong>Tier-2 Iteration-Level Subsampling &amp; Capping:</strong> Subsamples agents from the master 
 *       subspace at the start of each simulation iteration, applying runtime population caps 
 *       ({@code agentsPerIteration}) to maintain scalable control over active scenario agents.</li>
 *   <li><strong>Unique ID/Tag Mapping:</strong> Allocates and manages unique numeric sequence tags (e.g., 4-digit 
 *       runtime tracking slots starting from 1001) for active iteration agents. This provides lightweight 
 *       identifiers that synchronize Java state requests with external communication endpoints.</li>
 *   <li><strong>Real-Time Replanning Gatekeeping:</strong> Implements safety checks ({@code shouldReplan}) 
 *       during the mobsim execution to verify that selected agents possess valid active plans and remaining 
 *       trip elements before triggering within-day updates or interactions.</li>
 * </ol>
 * 
 * @author Multi-Agent Scenario Simulation Architecture
 */
public class AgentSelector { 
    private static final Logger log = LogManager.getLogger(AgentSelector.class);

    private static final double DEFAULT_TRAIN_PERCENTAGE = 0.10;
    protected static final double DEFAULT_TEST_TO_TRAIN_RATIO = 0.25;
        
    private final Scenario scenario;
    private final Long randomSeed;
    private final int numAgentsPerIteration;
    private final WithinDayConfigGroup configGroup;

    // Master pool of agents eligible for scenario tracking throughout the entire simulation run
    private final Set<Id<Person>> simulationAgentSubspace = new HashSet<>();
    private final Set<Id<Person>> simulationAgentTestSubspace = new HashSet<>();
    
    // Train and test agents of withinday.agentFilterList (both empty = percentage based sampling)
    private final List<Id<Person>> filterTrainAgents = new ArrayList<>();
    private final List<Id<Person>> filterTestAgents = new ArrayList<>();
    private Boolean lastPoolWasTest = null;

    // Active subset of agents participating in the current iteration (Tier 2)
    private final Set<Id<Person>> selectedAgents = new HashSet<>();
    private int totalAgents;
    
    // Set of pre-allocated unique numeric tags mapped to active agents for communication integrity
    private final Set<Integer> uniqueAgentTags = new HashSet<>();
    
    // Direct mapping linking each active agent ID to its unique iteration-specific numeric tag
    private final Map<Id<Person>, Integer> agentIterationTags = new HashMap<>();

    /**
     * Constructs a new AgentSelector instance via dependency injection.
     * 
     * @param scenario The MATSim scenario containing the population and network.
     * @param seed     The random seed used for reproducible shuffling.
     * @param log      The Log4j logger for outputting status and warnings.
     */
    @Inject
    public AgentSelector(Scenario scenario, WithinDayConfigGroup configGroup) {
        this.scenario = scenario;
        this.randomSeed = scenario.getConfig().global().getRandomSeed();
        this.configGroup = configGroup;
        this.numAgentsPerIteration = this.configGroup.getAgentsPerIteration();

        createUniqueTags();
    }
    
    /**
     * Assigns the total number of agents to be filtered through in the simulation.
     */
    protected int samplingBaseSize(int eligibleCount) {return eligibleCount;}

    /**
     * Returns the selected agent set participating in the current simulation iteration.
     * 
     * @return An unmodifiable {@link Set} of agent IDs ({@link Id<Person>}) 
     *         currently active in this iteration's scenario run.
     */
    public Set<Id<Person>> getSelectedAgents() {return Collections.unmodifiableSet(selectedAgents);}

    /**
     * Retrieves the unique numeric tag assigned to an agent ID for the current iteration.
     * 
     * @param agentId The unique identifier of the person/agent whose tag is being requested.
     * @return The 4-digit integer tag mapped to the agent, or -1 if the agent is not selected
     * or missing in the current iteration.
     */
    public int getAgentTag(Id<Person> agentId) {
        if (agentIterationTags.containsKey(agentId)) {
            return agentIterationTags.get(agentId);
        }
        log.warn("AgentSelector: Requested unique tag for unselected or missing agent ID in current iteration: {}. Returning -1.", agentId);
        return -1;
    }

    /**
     * Retrieves the unique numeric tag assigned to an agent using their string-based ID for the current iteration.
     * 
     * @param agentIdStr The string representation of the person/agent identifier.
     * @return The 4-digit integer tag mapped to the agent, or -1 if the agent is not found or unselected.
     */
    public int getAgentTag(String agentIdStr) {return getAgentTag(Id.createPersonId(agentIdStr));}

    /**
     * Returns an unmodifiable set containing all pre-allocated unique tags available for assignment.
     * 
     * @return An unmodifiable Set of Integer representing the available unique agent tags.
     */
    public Set<Integer> getUniqueAgentTags() {return Collections.unmodifiableSet(uniqueAgentTags);}

    /**
     * Sets up the fixed master pool of agents.
     * The agents are taken from {@code withinday.agentFilterList}, or selected by percentage sampling (defaulting to 10%).
     */
    public void sampleAgentsForSimulation() {
        simulationAgentSubspace.clear();
        filterTrainAgents.clear();
        filterTestAgents.clear();
        lastPoolWasTest = null;

        if (this.configGroup == null) {
            log.error("AgentSelector: WithinDayConfigGroup is null! Cannot initialize simulation subspace.");
            return;
        }

        if (hasAgentFilterList()) {
            String filterList = this.configGroup.getAgentFilterList().trim();
            if (loadAgentFilterList(filterList)) return;
            log.warn("AgentSelector: agent filter list has no usable train agents -> falling back to percentage based sampling.");
        }

        double samplingPercentage = this.configGroup.getSamplingPercentage();
        double trainPercentage = (samplingPercentage > 0.0) ? samplingPercentage : DEFAULT_TRAIN_PERCENTAGE;
        for (Person p : sampleTrainTestSplit(trainPercentage)) {
            simulationAgentSubspace.add(p.getId());
        }
    }

    // ------------------------------------------------------------------
    // Agent filter list (withinday.agentFilterList)
    // ------------------------------------------------------------------

    /**
     * Whether {@code withinday.agentFilterList} is set.
     */
    protected boolean hasAgentFilterList() {
        String value = (this.configGroup == null) ? null : this.configGroup.getAgentFilterList();
        return value != null && !value.isBlank();
    }

    /**
     * Last iteration that is a training iteration. Up to and including it, the active agents are drawn from the
     * train list of the agent filter list, afterwards from the test list. The base class has no training phase;
     * subclasses return the cutoff of their training configuration.
     */
    protected int trainingCutoffIteration() {return Integer.MAX_VALUE;}

    /**
     * Called after the train and test agents of the agent filter list were set (hook for extra checks or logging).
     */
    protected void onAgentFilterListLoaded(List<Id<Person>> train, List<Id<Person>> test) {}

   /**
     * Reads {@code withinday.agentFilterList} and fills the train and test subspace from it. The value is either
     * <ul>
     *   <li>a path to a csv file with {@code agent_id} and {@code role}/{@code split} columns: train and test agents are
     *       listed explicitly, or</li>
     *   <li>a simple comma separated list of agent ids (or a csv without a role column): the train and test agents are the same.</li>
     * </ul>
     *
     * @return {@code true} if the lists were used; {@code false} if no train agent of the list exists in the population
     *         (the caller then falls back to percentage based sampling).
     * @throws IllegalStateException if a csv file cannot be read (a wrong path must not silently change the experiment).
     */
    private boolean loadAgentFilterList(String value) {
        AgentFilterListReader.Result result;
        try {
            result = AgentFilterListReader.parse(resolveFilterListFile(value));
        } catch (IOException | RuntimeException e) {
            throw new IllegalStateException("Cannot read file: " + e.getMessage(), e);
        }

        List<Id<Person>> train = resolveAgents(result.train, "train");
        List<Id<Person>> test = resolveAgents(result.test, "test");
        if (train.isEmpty()) return false;

        filterTrainAgents.addAll(train);
        filterTestAgents.addAll(test);
        setSimulationSubspaces(train, test);

        onAgentFilterListLoaded(train, test);
        return true;
    }

    /**
     * A csv given as a bare or relative file name is looked up like every other MATSim input file: as given
     * (working directory), otherwise relative to the folder of the config file. An id list is returned unchanged.
     */
    private String resolveFilterListFile(String value) {
        String v = value.trim();
        if (!AgentFilterListReader.isFile(v)) return value;
        try {
            URL url = ConfigGroup.getInputFileURL(this.scenario.getConfig().getContext(), v);
            String resolved = Paths.get(url.toURI()).toString();

            return resolved;
        } catch (Exception e) {
            log.warn("AgentSelector: agent filter list '{}' was not found ({}).", v, this.scenario.getConfig().getContext());
            return value;
        }
    }
    
    /**
     * Turns agent id strings into population ids; ids that are not in the population are dropped with a warning.
     */
    private List<Id<Person>> resolveAgents(List<String> ids, String listName) {
        List<Id<Person>> resolved = new ArrayList<>();
        int missing = 0;
        for (String idString : ids) {
            Id<Person> id = Id.createPersonId(idString);
            if (scenario.getPopulation().getPersons().containsKey(id)) {
                resolved.add(id);
            } else if (missing++ < 5) {
                log.warn("AgentSelector: {} agent '{}' of the filter list is not in the population.", listName, idString);
            }
        }
        if (missing > 0) log.warn("AgentSelector: {} of {} {} agents are not in the population and were dropped.", missing, ids.size(), listName);
        return resolved;
    }

    /**
     * Replaces the train and test subspace with explicit agent lists.
     */
    private void setSimulationSubspaces(Collection<Id<Person>> train, Collection<Id<Person>> test) {
        simulationAgentSubspace.clear();
        simulationAgentSubspace.addAll(train);
        simulationAgentTestSubspace.clear();
        simulationAgentTestSubspace.addAll(test);
    }

    /**
     * Returns the agents from which the active agents of the given iteration are drawn: with an agent filter list
     * the train list up to and including {@link #trainingCutoffIteration()} and the test list afterwards; a run with
     * {@code withinday.dataset=test} always uses the test list. Without a filter list it is the simulation subspace.
     *
     * @return A modifiable list that the caller shuffles and truncates.
     */
    private List<Id<Person>> iterationPool(int iteration) {
        if (filterTrainAgents.isEmpty()) return new ArrayList<>(simulationAgentSubspace);

        boolean testPhase = "test".equalsIgnoreCase(WithinDayConfigGroup.getDataSetType()) || iteration > trainingCutoffIteration();
        boolean useTest = testPhase && !filterTestAgents.isEmpty();

        if (lastPoolWasTest == null || lastPoolWasTest != useTest) {
            log.info("AgentSelector: iteration {} draws its agents from the {} list ({} agents; training cutoff iteration {}).",
                    iteration, useTest ? "TEST" : "TRAIN", useTest ? filterTestAgents.size() : filterTrainAgents.size(), trainingCutoffIteration());
            if (testPhase && !useTest) {
                log.warn("AgentSelector: test phase reached but the filter list has no test agents -> using the train list.");
            }
            lastPoolWasTest = useTest;
        }
        return new ArrayList<>(useTest ? filterTestAgents : filterTrainAgents);
    }

    /**
     * Splits the population into a disjoint test and train set and returns the one
     * requested by {@code configGroup.getDataSetType()} ("train" or "test").
     * <p>
     * Procedure:
     * <ol>
     *   <li>Sort all eligible persons by ID, so the result does not depend on the
     *       iteration order of the population map.</li>
     *   <li><strong>Test set first:</strong> shuffle with a fixed seed and take
     *       {@link #DEFAULT_TEST_PERCENTAGE} of the population.</li>
     *   <li><strong>Remove the test persons</strong> from the pool.</li>
     *   <li><strong>Train set:</strong> shuffle the remaining pool with a second fixed seed
     *       and take {@code trainPercentage} of the <em>whole</em> population (capped at the
     *       size of the remaining pool).</li>
     * </ol>
     * Both seeds are fixed, so the same population always yields the same sets. The test
     * set is also identical whether the run is a train run or a test run, because it never
     * depends on the train percentage.
     *
     * @param trainPercentage fraction of the whole population to use for training, in (0, 1].
     * @return the persons of the requested data set.
     */
    private List<Person> sampleTrainTestSplit(double trainPercentage) {
        // Deterministic base order
        List<Person> allPersons = new ArrayList<>();
        for (Person person : scenario.getPopulation().getPersons().values()) {
            if (isEligiblePerson(person)) {
                allPersons.add(person);
            }
        }
        allPersons.sort(Comparator.comparing(p -> p.getId().toString()));
        int total = allPersons.size();
 
        if (total < 2) {
            log.warn("AgentSelector: Population has {} eligible person(s); cannot create a disjoint train/test split.", total);
        }
 
        // Draw the test set first
        long testSeed = configGroup.getSplitSeed();
        long trainSeed = testSeed + 1L;
        
        // Sample the train dataset
        int samplePopulationSize = samplingBaseSize(total);
        int requestedTrain = (int) Math.max(1, Math.round(samplePopulationSize * trainPercentage));
        int maxTrain = (int) Math.floor(samplePopulationSize / (1.0 + DEFAULT_TEST_TO_TRAIN_RATIO));
        int numTrain = Math.max(1, Math.min(requestedTrain, Math.min(maxTrain, samplePopulationSize - 1)));

        if (numTrain < requestedTrain) {
            log.warn("AgentSelector: requested {} train agents but only {} fit in the eligible pool of {}.",
                    requestedTrain, numTrain, samplePopulationSize);
        }

        List<Person> shuffledForTrain = new ArrayList<>(allPersons);
        Collections.shuffle(shuffledForTrain, new Random(trainSeed));
        List<Person> trainSet = new ArrayList<>(shuffledForTrain.subList(0, numTrain));

        // Sample the test dataset from the remaining space
        List<Person> remainingPool = new ArrayList<>();
        for (Person p : allPersons) {
            if (!trainSet.contains(p)) {
                remainingPool.add(p);
            }
        }

        Collections.shuffle(remainingPool, new Random(testSeed));

        // Test set size is 20% of the train set size (i.e., a 20:80 ratio)
        int numTest = (int) Math.max(1, Math.round(trainSet.size() * DEFAULT_TEST_TO_TRAIN_RATIO));
        numTest = Math.min(numTest, remainingPool.size());

        List<Person> testSet = new ArrayList<>(remainingPool.subList(0, numTest));

        for (Person p : testSet) {
            simulationAgentTestSubspace.add(p.getId());
        }

        log.info("AgentSelector: Split population of {} into {} test and {} train agents (disjoint; test seed {}, train seed {}).",
        total, testSet.size(), trainSet.size(), testSeed, trainSeed);
 
        // Return the requested data set
        String dataSetType = this.configGroup.getDataSetType();
        boolean useTest = dataSetType != null && dataSetType.trim().equalsIgnoreCase("test");
 
        if (useTest) {
            log.info("AgentSelector: dataSetType = 'test' -> simulation subspace is the test set ({} agents).", testSet.size());
            return testSet;
        }
 
        if (dataSetType == null || !dataSetType.trim().equalsIgnoreCase("train")) {
            log.warn("AgentSelector: Unknown dataSetType '{}'; defaulting to 'train'.", dataSetType);
        }

        log.info("AgentSelector: dataSetType = 'train' -> simulation subspace is the train set ({} agents).", trainSet.size());
        return trainSet;
    }

    /**
     * Creates and initializes the unique 4-digit runtime tag slots and saves them 
     * into the uniqueAgentTags set.
     */
    public void createUniqueTags() {
        uniqueAgentTags.clear();

        if (this.numAgentsPerIteration <= 0) {
            log.warn("AgentSelector: agentsPerIteration is set to 0 or negative. No unique tags created.");
            return;
        }

        int tagCounter = 1001;
        for (int i = 0; i < this.numAgentsPerIteration; i++) {
            int currentTag = tagCounter++;
            uniqueAgentTags.add(currentTag);
        }

        log.info("AgentSelector: Successfully initialized {} unique tag slots in uniqueAgentTags (1001 to {}).", 
                uniqueAgentTags.size(), tagCounter - 1);
    }

    /**
     * Returns the number of persons sampled from the entire population, i.e. the
     * train or test set (or the explicit agent list) chosen in {@link #sampleAgentsForSimulation()}.
     * 
     * @return The number of agents in the simulation subspace; 0 if it has not been sampled yet.
     */
    public int getSimulationSubspaceSize() {return simulationAgentSubspace.size();}

    /**
     * Returns the person id of the agents sampled as train cases
     * 
     * @return {@set<Id<Person>>}} of agents {@Id} in the simulation train subspace
     */
    public Set<Id<Person>> getAgentsFromSimulationSubspace() {return simulationAgentSubspace;}

    /**
     * Returns the number of persons sampled as test cases, i.e. the
     * train or test set (or the explicit agent list) chosen in {@link #sampleAgentsForSimulation()}.
     * 
     * @return The number of agents in the simulation subspace; 0 if it has not been sampled yet.
     */
    public int getSimulationTestSize() {return simulationAgentTestSubspace.size();}

    /**
     * Returns the person id of the agents sampled as test cases
     * 
     * @return {@set<Id<Person>>}} of agents {@Id} in the simulation train subspace
     */
    public Set<Id<Person>> getAgentsFromSimulationTestSubspace() {return simulationAgentTestSubspace;}

    /**
     * Samples agents from subspace for the current iteration.
     *
     * @param iteration Current MATSim iteration.
     * @param samplingPercentage Value in [0,1]. Ignored if fixedAgentIds is non-empty.
     * @param fixedAgentIds Explicit agent IDs (overrides percentage sampling).
     */
    public void sampleAgentsForIteration(int iteration) {
        selectedAgents.clear();

        List<Id<Person>> poolList = iterationPool(iteration);
        long dynamicSeed = (iteration * 31L) + this.randomSeed;
        Random iterationRandom = new Random(dynamicSeed);
        Collections.shuffle(poolList, iterationRandom);

        int limit = poolList.size();
        if (this.numAgentsPerIteration > 0 && this.numAgentsPerIteration < limit) {
            limit = this.numAgentsPerIteration;
        }

        List<Id<Person>> sampledSubset = new ArrayList<>();
        for (int i = 0; i < limit && i < poolList.size(); i++) {
            sampledSubset.add(poolList.get(i));
        }

        // Delegate assignment to private helper method
        assignTagsToAgentIds(sampledSubset);

        log.info("AgentSelector: Iteration {} sampled and assigned {} active agents to unique tags.", 
                iteration, selectedAgents.size());
    }

    /**
     * Maps each selected agents to an unique tag.
     * @param sampledSubset Sampled agent Ids from the sub space donor pool.
     */
    private void assignTagsToAgentIds(List<Id<Person>> sampledSubset) {
        List<Integer> tagList = new ArrayList<>(uniqueAgentTags);
        Collections.sort(tagList);

        int i = 0;
        for (Integer tag : tagList) {
            if (i >= sampledSubset.size()) {
                break;
            }
            Id<Person> agentId = sampledSubset.get(i++);
            selectedAgents.add(agentId);
            agentIterationTags.put(agentId, tag);
        }
    }

    /**
     * Determines whether a MATSim agent should enter the replanning process 
     * at the current simulation step.
     * 
     * An agent is eligible for RL replanning only if:
     *     The agent was sampled for the current iteration.
     *     The agent has a valid current plan element.
     *     The agent has a future trip available that can be modified.
     * 
     * @param agent The MATSim simulation agent being evaluated.
     * @return {@code true} if the agent is selected for replanning in the current iteration; {@code false} otherwise.
     **/
    public boolean shouldReplan(MobsimAgent agent) {

        if (!selectedAgents.contains(agent.getId())) {
            return false;
        }

        Integer currentPlanElementIndex = WithinDayAgentUtils.getCurrentPlanElementIndex(agent);
        Plan plan = WithinDayAgentUtils.getModifiablePlan(agent);
        Integer maxPlanElementIndex =plan.getPlanElements().size();
        
        if (currentPlanElementIndex == null || currentPlanElementIndex >=  maxPlanElementIndex - 1) {
            return false;
        }

        return true;
    }

    /** 
     * Checks whether a specific agent ID is included in the active 
     * tracking list for the current simulation iteration.
     * 
     * @param id The agent ID ({@link Id<Person>}) to check.
     * @return {@code true} if the agent is active in the current iteration; {@code false} otherwise.
     */
    public boolean contains(Id<Person> id) {return selectedAgents.contains(id);}

    /** 
     * Resets and clears the active agent selection lists and their 
     * corresponding runtime tracking tags for the current iteration.
     */
    public void reset() {
        selectedAgents.clear();
        agentIterationTags.clear();
    }

    /**
     * Determines whether a given person from the population is eligible 
     * for inclusion during the initial scenario sampling phase.
     * 
     * @param person The MATSim person object being evaluated.
     * @return {@code true} if the person meets eligibility criteria; {@code false} to exclude them.
     */
    protected boolean isEligiblePerson(Person person) {return true;}    
}