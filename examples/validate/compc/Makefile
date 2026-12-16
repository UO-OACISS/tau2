include $(TAU_TEST_MAKEFILE)

# I'm using -optLinkReset because I don't want to link in MPI, otherwise I may not
# be able to run the resulting executable
TAU_INST_OPTS   ?= -optCompInst
CC		= $(TAU_COMPILER) $(TAU_CC) $(TAU_INST_OPTS) -optNoRevert -optVerbose  -optLinkReset="$(shell $(TAU_BIN_DIR)/tau_cc.sh -tau:showsharedlibs)"
RM 	      	= /bin/rm -f
TARGET	      	= simple

##############################################

all:		$(TARGET)	

$(TARGET):	$(TARGET).o
	$(CC) $(TARGET).o -o $@

$(TARGET).o : $(TARGET).c
	$(CC) -c $(TARGET).c

clean:
	$(RM) $(TARGET) $(TARGET).o $(TARGET).pdb $(TARGET).inst.*


##############################################
